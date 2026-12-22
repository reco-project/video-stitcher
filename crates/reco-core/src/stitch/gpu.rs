//! Unified GPU stitching backend: pipelines, frame upload, native staging,
//! packed YUV delivery, interactive preview, and single-camera lens preview.

use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};

use super::StitchError;
use crate::calibration::{Calibration, Framing, Lens, Projection};
use crate::geometry::RenderPose;
#[cfg(feature = "profiling")]
use crate::gpu::gpu_timestamps::{GpuPassKind, GpuPassTimer};
use crate::gpu::importer::{NativeImporter, PreviewFrame};
use crate::gpu::yuv_converter::{YuvConvertError, YuvConverter};
use crate::gpu::{GpuContext, readback_rgba_sync};
use crate::projection::SphericalMap;
use crate::render::adaptive_color::{
    AdaptiveColorController, DEFAULT_UPDATE_INTERVAL as ADAPTIVE_UPDATE_INTERVAL, SceneSampleTable,
};
use crate::render::color::{
    ColorGrade, ColorGradeMode, OutputColorMode, YuvColor, YuvMatrix, YuvSampleFormat,
    effective_delivery_matrix,
};
use crate::render::color_match::{
    CameraColorTransform, ColorMatchMode, ColorMatchSolver, DEFAULT_UPDATE_INTERVAL, OverlapTable,
};
use crate::render::planes::Nv12Planes;
use crate::render::renderer::{
    GpuPixelFormat, InputFormat, RenderError, VideoSampling, video_bind_group,
    video_compilation_options, video_plane, video_sampler, video_texture_layout, write_video_plane,
};
use crate::render::viewport::ViewportSize;
use crate::render::{
    GpuPass, GpuProgram, PipelineError, displayed_stream_size, validate_camera_rotations,
};
use crate::sink::DeliveryFormat;
#[cfg(test)]
use crate::sink::OutputFrame;
use crate::source::{CameraBinding, FrameSet, Nv12Data, P010Data, StreamLayout, Yuv420pData};

const BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@vertex fn vs_blit(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i & 1u) << 2u) - 1.0, f32((i & 2u) << 1u) - 1.0, 0.0, 1.0);
}
@fragment fn fs_blit(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src_tex, vec2<i32>(pos.xy), 0);
}
"#;

const LENS_PREVIEW_WGSL: &str = concat!(
    include_str!("../shaders/video_sampling.wgsl"),
    include_str!("../shaders/lens_mapping.wgsl"),
    r#"
struct LensPreviewUniforms { intrinsics: vec4<f32>, dist: vec4<f32>, flags: vec4<u32>, params: vec4<f32>, grade_gain_contrast: vec4<f32>, grade_tone_chroma: vec4<f32> };
@group(0) @binding(0) var t_y: texture_2d<f32>;
@group(0) @binding(1) var t_u: texture_2d<f32>;
@group(0) @binding(2) var t_v: texture_2d<f32>;
@group(0) @binding(3) var s_video: sampler;
@group(1) @binding(0) var<uniform> u: LensPreviewUniforms;
struct LensVertexOut { @builtin(position) clip_position: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> LensVertexOut {
    let p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0))[vid];
    return LensVertexOut(vec4<f32>(p, 0.0, 1.0), vec2<f32>(0.5 * (p.x + 1.0), 0.5 * (1.0 - p.y)));
}
@fragment fn fs_main(in: LensVertexOut) -> @location(0) vec4<f32> {
    let uv = in.uv * 2.0 - vec2<f32>(0.5);
    let sample_uv = select(lens_uv(uv, u.intrinsics, u.dist, u.params.x), uv, u.params.x < 0.0);
    let ddx = dpdx(sample_uv);
    let ddy = dpdy(sample_uv);
    if !(sample_uv.x >= 0.0 && sample_uv.x <= 1.0 && sample_uv.y >= 0.0 && sample_uv.y <= 1.0) {
        return vec4<f32>(0.0);
    }
    let rgb = apply_output_color(sample_video_aa(sample_uv, ddx, ddy, u.flags).rgb, u.flags.w, u.grade_gain_contrast, u.grade_tone_chroma);
    return vec4<f32>(rgb, 1.0);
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
    grade_gain_contrast: [f32; 4],
    grade_tone_chroma: [f32; 4],
}

struct LensPreviewState {
    shader: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    uniform: (wgpu::Buffer, wgpu::BindGroup),
    pipelines: Option<(wgpu::TextureFormat, [Option<wgpu::RenderPipeline>; 4])>,
}

impl LensPreviewState {
    fn new(
        dev: &wgpu::Device,
        tex_layout: &wgpu::BindGroupLayout,
        uni_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = wgsl_module(dev, "lens_preview", LENS_PREVIEW_WGSL);
        let layout = pipeline_layout(dev, "lens_preview_layout", &[tex_layout, uni_layout]);
        let uniform = uniform_slot(
            dev,
            uni_layout,
            std::mem::size_of::<LensPreviewUniforms>(),
            "lens_preview",
        );
        Self {
            shader,
            layout,
            uniform,
            pipelines: None,
        }
    }

    fn pipeline(
        &mut self,
        dev: &wgpu::Device,
        format: wgpu::TextureFormat,
        extended: bool,
        graded: bool,
    ) -> &wgpu::RenderPipeline {
        let make = |ext, grd| {
            fullscreen_pipeline(
                dev,
                "lens_preview_pipeline",
                &self.layout,
                &self.shader,
                ("vs_main", "fs_main"),
                format,
                None,
                video_compilation_options(ext, grd),
            )
        };
        if self.pipelines.as_ref().is_none_or(|p| p.0 != format) {
            self.pipelines = Some((format, [None, None, None, None]));
        }
        let (_, slots) = self.pipelines.as_mut().expect("populated");
        let idx = usize::from(extended) | (usize::from(graded) << 1);
        slots[idx].get_or_insert_with(|| make(extended, graded))
    }
}

struct PlaneTextures {
    y: wgpu::Texture,
    u: wgpu::Texture,
    v: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

#[derive(Clone)]
enum UploadedImage {
    Yuv420p(Weak<Yuv420pData>),
    Nv12(Weak<Nv12Data>),
    P010(Weak<P010Data>),
}

struct StreamUpload {
    size: (u32, u32),
    planes: OnceLock<PlaneTextures>,
    uploaded: Option<UploadedImage>,
}

struct CachedRigGpu {
    cameras: Vec<crate::projection::RigCamera>,
    lenses: Vec<Lens>,
    framing: Framing,
    cam_count: usize,
    cams:
        [crate::projection::camera_rig::RigCamGpu; crate::projection::camera_rig::MAX_GPU_CAMERAS],
}

const COLOR_MATCH_GATHER_WGSL: &str = concat!(
    include_str!("../shaders/video_sampling.wgsl"),
    include_str!("../shaders/color_match_gather.wgsl"),
);

const SCENE_LIGHTING_GATHER_WGSL: &str = concat!(
    include_str!("../shaders/video_sampling.wgsl"),
    include_str!("../shaders/scene_lighting_gather.wgsl"),
);

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SampleGatherUniforms {
    flags: [u32; 4],
    uv_xform: [f32; 4],
    uv_clamp: [f32; 4],
    range: [u32; 4],
}

struct PendingGatherReadback {
    rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    generation: u64,
}

struct GpuSampleGatherResources {
    label: &'static str,
    shader: wgpu::ShaderModule,
    gather_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: [Option<wgpu::ComputePipeline>; 2],
    uniform_bufs: [wgpu::Buffer; crate::projection::camera_rig::MAX_GPU_CAMERAS],
    uv_buffer: wgpu::Buffer,
    out_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    staging_bytes: usize,
    camera_bgs: [wgpu::BindGroup; crate::projection::camera_rig::MAX_GPU_CAMERAS],
    pending: Option<PendingGatherReadback>,
}

impl GpuSampleGatherResources {
    fn new(
        device: &wgpu::Device,
        texture_layout: &wgpu::BindGroupLayout,
        label: &'static str,
        wgsl: &'static str,
        sample_uvs: &[[f32; 2]],
    ) -> Self {
        let shader = wgsl_module(device, label, wgsl);
        let gather_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = pipeline_layout(device, label, &[texture_layout, &gather_layout]);
        let uniform_bufs = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label}_uniform_{i}")),
                size: std::mem::size_of::<SampleGatherUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let (uv_buffer, out_buffer, staging_buffer, staging_bytes, camera_bgs) =
            Self::build_table_buffers(device, label, &gather_layout, &uniform_bufs, sample_uvs);
        Self {
            label,
            shader,
            gather_layout,
            pipeline_layout,
            pipelines: [None, None],
            uniform_bufs,
            uv_buffer,
            out_buffer,
            staging_buffer,
            staging_bytes,
            camera_bgs,
            pending: None,
        }
    }

    fn build_table_buffers(
        device: &wgpu::Device,
        label: &'static str,
        gather_layout: &wgpu::BindGroupLayout,
        uniform_bufs: &[wgpu::Buffer; crate::projection::camera_rig::MAX_GPU_CAMERAS],
        sample_uvs: &[[f32; 2]],
    ) -> (
        wgpu::Buffer,
        wgpu::Buffer,
        wgpu::Buffer,
        usize,
        [wgpu::BindGroup; crate::projection::camera_rig::MAX_GPU_CAMERAS],
    ) {
        use wgpu::util::DeviceExt;
        let uv_bytes: &[u8] = bytemuck::cast_slice(sample_uvs);
        let uv_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label}_uvs")),
            contents: uv_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let staging_bytes = sample_uvs.len() * std::mem::size_of::<[f32; 4]>();
        let out_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}_out")),
            size: staging_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buffer = create_gather_staging(device, label, staging_bytes);
        let camera_bgs = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{label}_bg_{i}")),
                layout: gather_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_bufs[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: uv_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_buffer.as_entire_binding(),
                    },
                ],
            })
        });
        (
            uv_buffer,
            out_buffer,
            staging_buffer,
            staging_bytes,
            camera_bgs,
        )
    }

    fn rebuild_table(&mut self, device: &wgpu::Device, sample_uvs: &[[f32; 2]]) {
        self.pending = None;
        let (uv_buffer, out_buffer, staging_buffer, staging_bytes, camera_bgs) =
            Self::build_table_buffers(
                device,
                self.label,
                &self.gather_layout,
                &self.uniform_bufs,
                sample_uvs,
            );
        self.uv_buffer = uv_buffer;
        self.out_buffer = out_buffer;
        self.staging_buffer = staging_buffer;
        self.staging_bytes = staging_bytes;
        self.camera_bgs = camera_bgs;
    }

    fn ensure_pipelines(&mut self, device: &wgpu::Device, need_std: bool, need_ext: bool) {
        if need_std && self.pipelines[0].is_none() {
            self.pipelines[0] = Some(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some(&format!("{}_pipeline", self.label)),
                    layout: Some(&self.pipeline_layout),
                    module: &self.shader,
                    entry_point: Some("main"),
                    compilation_options: video_compilation_options(false, false),
                    cache: None,
                },
            ));
        }
        if need_ext && self.pipelines[1].is_none() {
            self.pipelines[1] = Some(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some(&format!("{}_pipeline_ext", self.label)),
                    layout: Some(&self.pipeline_layout),
                    module: &self.shader,
                    entry_point: Some("main"),
                    compilation_options: video_compilation_options(true, false),
                    cache: None,
                },
            ));
        }
    }

    /// Poll a pending async staging readback and return gathered samples if ready and matching `generation`.
    fn poll_pending(
        &mut self,
        gpu: &GpuContext,
        generation: u64,
        expected_bytes: usize,
    ) -> Option<Vec<[f32; 4]>> {
        self.pending.as_ref()?;
        if gpu.is_device_lost() {
            self.pending = None;
            return None;
        }
        let _ = gpu.device().poll(wgpu::PollType::Poll);
        let recv = self.pending.as_ref().expect("checked above").rx.try_recv();
        match recv {
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Ok(Ok(())) => {
                let pending = self.pending.take().expect("checked above");
                if gpu.is_device_lost() {
                    return None;
                }
                let mut gathered = None;
                {
                    let mapped = self.staging_buffer.slice(..).get_mapped_range();
                    if pending.generation == generation
                        && mapped.len() == self.staging_bytes
                        && self.staging_bytes == expected_bytes
                    {
                        gathered = Some(bytemuck::cast_slice::<u8, [f32; 4]>(&mapped).to_vec());
                    }
                }
                if !gpu.is_device_lost() {
                    self.staging_buffer.unmap();
                }
                gathered
            }
            Ok(Err(_)) | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.pending = None;
                if !gpu.is_device_lost() {
                    self.staging_buffer =
                        create_gather_staging(gpu.device(), self.label, self.staging_bytes);
                }
                None
            }
        }
    }
}

fn create_gather_staging(
    device: &wgpu::Device,
    label: &'static str,
    byte_len: usize,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{label}_staging")),
        size: byte_len as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

fn compute_gather_supported(
    device: &wgpu::Device,
    camera_ranges: &[(usize, usize)],
    total_slots: usize,
) -> Result<(), String> {
    let limits = device.limits();
    if limits.max_compute_workgroup_size_x < 64
        || limits.max_compute_workgroup_size_y < 1
        || limits.max_compute_workgroup_size_z < 1
        || limits.max_compute_invocations_per_workgroup < 64
    {
        return Err(format!(
            "compute workgroup limit too small (size={}x{}x{}, invocations={})",
            limits.max_compute_workgroup_size_x,
            limits.max_compute_workgroup_size_y,
            limits.max_compute_workgroup_size_z,
            limits.max_compute_invocations_per_workgroup
        ));
    }
    if limits.max_storage_buffers_per_shader_stage < 2 {
        return Err(format!(
            "compute storage buffer bindings per stage too small ({})",
            limits.max_storage_buffers_per_shader_stage
        ));
    }
    let max_groups = camera_ranges
        .iter()
        .map(|&(_, count)| (count as u32).div_ceil(64))
        .max()
        .unwrap_or(0);
    if max_groups > limits.max_compute_workgroups_per_dimension {
        return Err(format!(
            "sample gather dispatch {max_groups} exceeds max_compute_workgroups_per_dimension {}",
            limits.max_compute_workgroups_per_dimension
        ));
    }
    let out_bytes = total_slots * std::mem::size_of::<[f32; 4]>();
    let points_bytes = total_slots * std::mem::size_of::<[f32; 2]>();
    let max_bytes = out_bytes.max(points_bytes);
    if max_bytes as u64 > limits.max_buffer_size
        || max_bytes as u32 > limits.max_storage_buffer_binding_size
    {
        return Err(format!(
            "sample gather buffer {max_bytes} B exceeds device limits (max_buffer_size={}, max_storage_buffer_binding_size={})",
            limits.max_buffer_size, limits.max_storage_buffer_binding_size
        ));
    }
    Ok(())
}

struct GpuColorMatchState {
    mode: ColorMatchMode,
    update_interval: u32,
    frames_since_gather: u32,
    warm_started: bool,
    generation: u64,
    last_preview_frame_id: Option<u64>,
    cached_key: Option<(Vec<crate::projection::RigCamera>, Vec<Lens>, Framing)>,
    cached_sampling: [Option<(YuvColor, u32, u32)>; crate::projection::camera_rig::MAX_GPU_CAMERAS],
    unsupported_logged: bool,
    table: OverlapTable,
    solver: ColorMatchSolver,
    gpu: Option<GpuSampleGatherResources>,
}

impl GpuColorMatchState {
    fn new(cam_count: usize) -> Self {
        Self {
            mode: ColorMatchMode::Off,
            update_interval: DEFAULT_UPDATE_INTERVAL,
            frames_since_gather: 0,
            warm_started: false,
            generation: 0,
            last_preview_frame_id: None,
            cached_key: None,
            cached_sampling: [None; crate::projection::camera_rig::MAX_GPU_CAMERAS],
            unsupported_logged: false,
            table: OverlapTable::empty(cam_count),
            solver: ColorMatchSolver::new(cam_count),
            gpu: None,
        }
    }

    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.warm_started = false;
        self.frames_since_gather = 0;
        self.last_preview_frame_id = None;
        self.solver.reset();
    }

    fn set_mode(&mut self, mode: ColorMatchMode) {
        if self.mode != mode {
            self.mode = mode;
            self.reset();
        }
    }

    fn invalidate_calibration(&mut self) {
        self.cached_key = None;
        self.reset();
    }

    fn transforms_array(
        &self,
    ) -> [CameraColorTransform; crate::projection::camera_rig::MAX_GPU_CAMERAS] {
        let mut out =
            [CameraColorTransform::IDENTITY; crate::projection::camera_rig::MAX_GPU_CAMERAS];
        for (dst, &src) in out.iter_mut().zip(self.solver.transforms()) {
            *dst = src;
        }
        out
    }

    fn poll_pending(&mut self, gpu: &GpuContext) {
        let expected = self.table.total_slots() * std::mem::size_of::<[f32; 4]>();
        let Some(samples) = self
            .gpu
            .as_mut()
            .and_then(|res| res.poll_pending(gpu, self.generation, expected))
        else {
            return;
        };
        self.solver.update_from_samples(&self.table, &samples);
    }
}

struct GpuAdaptiveColorState {
    mode: ColorGradeMode,
    update_interval: u32,
    frames_since_gather: u32,
    initial_sync_attempted: bool,
    generation: u64,
    last_preview_frame_id: Option<u64>,
    cached_key: Option<(Projection, Vec<Lens>, Framing)>,
    cached_sampling: [Option<(YuvColor, u32, u32)>; crate::projection::camera_rig::MAX_GPU_CAMERAS],
    unsupported_logged: bool,
    table: SceneSampleTable,
    controller: AdaptiveColorController,
    gpu: Option<GpuSampleGatherResources>,
}

impl GpuAdaptiveColorState {
    fn new(cam_count: usize) -> Self {
        Self {
            mode: ColorGradeMode::default(),
            update_interval: ADAPTIVE_UPDATE_INTERVAL,
            frames_since_gather: 0,
            initial_sync_attempted: false,
            generation: 0,
            last_preview_frame_id: None,
            cached_key: None,
            cached_sampling: [None; crate::projection::camera_rig::MAX_GPU_CAMERAS],
            unsupported_logged: false,
            table: SceneSampleTable::empty(cam_count),
            controller: AdaptiveColorController::new(),
            gpu: None,
        }
    }

    fn active_grade(&self) -> ColorGrade {
        match self.mode {
            ColorGradeMode::Static(grade) => grade,
            ColorGradeMode::Auto => self.controller.grade(),
        }
    }

    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.initial_sync_attempted = false;
        self.frames_since_gather = 0;
        self.last_preview_frame_id = None;
        self.controller.reset();
    }

    fn set_mode(&mut self, mode: ColorGradeMode) {
        if self.mode != mode {
            self.mode = mode;
            self.reset();
        }
    }

    fn invalidate_calibration(&mut self) {
        self.cached_key = None;
        self.reset();
    }

    fn poll_pending(&mut self, gpu: &GpuContext) {
        let expected = self.table.total_slots() * std::mem::size_of::<[f32; 4]>();
        let Some(samples) = self
            .gpu
            .as_mut()
            .and_then(|res| res.poll_pending(gpu, self.generation, expected))
        else {
            return;
        };
        self.controller.update_from_samples(&self.table, &samples);
    }
}

/// Owned packed delivery payload produced by [`GpuExecutor`] readback.
pub(crate) struct DeliveryOutput {
    pub(crate) data: Vec<u8>,
    pub(crate) dims: (u32, u32),
    pub(crate) format: DeliveryFormat,
    pub(crate) pts_us: Option<i64>,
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

/// Unified GPU stitching backend owning pipelines, uploads, native staging, delivery, and preview.
pub struct GpuExecutor {
    pub(crate) gpu: GpuContext,
    pub(crate) calibration: Calibration,
    pub(crate) viewport_size: ViewportSize,
    pub(crate) stream_layout: StreamLayout,
    pub(crate) input_format: InputFormat,
    output_format: wgpu::TextureFormat,
    pub(crate) color: YuvColor,
    pub(crate) output_color_mode: OutputColorMode,
    pub(crate) orientations: Vec<u32>,
    pub(crate) show_seam_line: bool,
    output_chart_override: Option<SphericalMap>,

    video_pipeline: wgpu::RenderPipeline,
    variant_pipelines: [OnceLock<wgpu::RenderPipeline>; 3],
    video_program: GpuProgram,
    video_shader: wgpu::ShaderModule,
    video_layout: wgpu::PipelineLayout,
    texture_layout: wgpu::BindGroupLayout,
    uniform_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_slots: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    rig_cache: Mutex<Option<CachedRigGpu>>,
    color_match: Mutex<GpuColorMatchState>,
    adaptive_color: Mutex<GpuAdaptiveColorState>,
    streams: Vec<StreamUpload>,
    render_target: OnceLock<(wgpu::Texture, wgpu::TextureView)>,
    blit_pipeline: OnceLock<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,
    blit_bind_group: OnceLock<wgpu::BindGroup>,
    lens_preview: Option<LensPreviewState>,

    pub(crate) importer: NativeImporter,
    delivery: Option<YuvConverter>,
    pub(crate) delivery_format: DeliveryFormat,
    delivery_color: YuvColor,
    #[cfg(feature = "profiling")]
    stitch_timer: Mutex<Option<GpuPassTimer<8>>>,
    #[cfg(feature = "profiling")]
    retired_yuv_timestamps: Option<crate::telemetry::GpuPassTimestampCoverage>,
}

impl GpuExecutor {
    /// Build a GPU backend on an existing [`GpuContext`].
    pub fn new(gpu: GpuContext, config: GpuExecutorConfig) -> Result<Self, StitchError> {
        let projection = &config.calibration.projection;
        let Some(program) = projection.gpu_program() else {
            return Err(StitchError::NoGpuProgram {
                projection: projection.name(),
            });
        };
        let delivery_format = if config.output_format == wgpu::TextureFormat::Rgb10a2Unorm {
            YuvConverter::validate_layout(
                &gpu,
                config.viewport_size.width,
                config.viewport_size.height,
                DeliveryFormat::P010,
            )
            .map_err(|e| StitchError::InvalidConfig(e.to_string()))?;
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
        if config.input_format == InputFormat::P010
            && !gpu
                .device()
                .features()
                .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            return Err(PipelineError::InvalidConfig {
                reason: "10-bit P010 input requires GPU TEXTURE_FORMAT_16BIT_NORM support".into(),
            }
            .into());
        }
        if config.viewport_size.width > limit || config.viewport_size.height > limit {
            return Err(PipelineError::InvalidConfig {
                reason: format!("viewport exceeds the device texture dimension limit {limit}"),
            }
            .into());
        }
        config
            .stream_layout
            .validate(
                projection.camera_count(),
                config.input_format != InputFormat::Rgba,
            )
            .map_err(|reason| PipelineError::InvalidConfig { reason })?;
        for (i, &(w, h)) in config.stream_layout.stream_sizes.iter().enumerate() {
            if w > limit || h > limit {
                return Err(PipelineError::InvalidConfig {
                    reason: format!("stream {i} dimensions {w}x{h} exceed the device texture dimension limit {limit}"),
                }.into());
            }
        }

        let device = gpu.device();
        let video_shader = wgsl_module(device, "projection_composite", program.wgsl);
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
        let video_layout = pipeline_layout(
            device,
            "stitch_pipeline_layout",
            &[&texture_layout, &uniform_layout],
        );
        let video_pipeline = fullscreen_pipeline(
            device,
            "stitch_render_pipeline",
            &video_layout,
            &video_shader,
            (program.vs_entry, program.fs_entry),
            config.output_format,
            Some(program.blend),
            video_compilation_options(false, false),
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
            .map(|_| uniform_slot(device, &uniform_layout, uniform_size, "camera"))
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
        let cam_count = projection.camera_count();
        log::info!(
            "GpuExecutor initialized: {}x{} output, projection '{}', GPU: {}",
            config.viewport_size.width,
            config.viewport_size.height,
            projection.name(),
            gpu.gpu_name()
        );
        #[cfg(feature = "profiling")]
        let stitch_timer = Mutex::new(GpuPassTimer::new(&gpu, GpuPassKind::Stitch, "stitch_pass"));
        Ok(Self {
            gpu,
            calibration: config.calibration,
            viewport_size: config.viewport_size,
            stream_layout: config.stream_layout,
            input_format: config.input_format,
            output_format: config.output_format,
            color: YuvColor {
                full_range: config.full_range,
                samples: if config.input_format == InputFormat::P010 {
                    YuvSampleFormat::P010
                } else {
                    YuvSampleFormat::Unorm8
                },
                ..Default::default()
            },
            output_color_mode: OutputColorMode::Passthrough,
            orientations,
            show_seam_line: false,
            output_chart_override: None,
            video_pipeline,
            variant_pipelines: [OnceLock::new(), OnceLock::new(), OnceLock::new()],
            video_program: program,
            video_shader,
            video_layout,
            texture_layout,
            uniform_layout,
            sampler,
            uniform_slots,
            rig_cache: Mutex::new(None),
            color_match: Mutex::new(GpuColorMatchState::new(cam_count)),
            adaptive_color: Mutex::new(GpuAdaptiveColorState::new(cam_count)),
            streams,
            render_target: OnceLock::new(),
            blit_pipeline: OnceLock::new(),
            blit_bind_group: OnceLock::new(),
            lens_preview: None,
            importer: NativeImporter::default(),
            delivery: None,
            delivery_format,
            delivery_color: YuvColor::default(),
            #[cfg(feature = "profiling")]
            stitch_timer,
            #[cfg(feature = "profiling")]
            retired_yuv_timestamps: None,
        })
    }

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

    pub(crate) fn render_target(&self) -> &wgpu::Texture {
        &self.output_target().0
    }

    pub(crate) fn set_source_color(&mut self, color: YuvColor) {
        if self.color != color {
            self.color = color;
            self.reset_temporal_color();
        }
        if self.delivery.is_none() {
            let matrix = effective_delivery_matrix(self.color, self.output_color_mode);
            self.set_delivery_matrix(matrix);
        }
    }

    pub(crate) fn set_output_color_mode(&mut self, mode: OutputColorMode) {
        self.output_color_mode = mode;
        if self.delivery.is_none() {
            let matrix = effective_delivery_matrix(self.color, self.output_color_mode);
            self.set_delivery_matrix(matrix);
        }
    }

    /// Active single-pass linear color grade (`ColorGrade::IDENTITY` = disabled).
    ///
    /// In [`ColorGradeMode::Auto`], returns the most recently adapted grade.
    pub fn color_grade(&self) -> ColorGrade {
        self.adaptive_color
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_grade()
    }

    /// Configure a fixed single-pass linear color grade (validated before applying).
    pub fn set_color_grade(&mut self, grade: ColorGrade) -> Result<(), PipelineError> {
        self.set_color_grade_mode(ColorGradeMode::Static(grade))
    }

    /// Active single-pass linear color grading mode (`Static` or `Auto`).
    pub fn color_grade_mode(&self) -> ColorGradeMode {
        self.adaptive_color
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mode
    }

    /// Configure single-pass linear color grading mode (`Static` or `Auto`).
    pub fn set_color_grade_mode(&mut self, mode: ColorGradeMode) -> Result<(), PipelineError> {
        let mode = mode.validated().map_err(|e| PipelineError::InvalidConfig {
            reason: e.to_string(),
        })?;
        self.adaptive_color
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_mode(mode);
        Ok(())
    }

    /// Reset temporal history and pending GPU readbacks for adaptive color grading and
    /// dynamic inter-camera color matching.
    pub fn reset_temporal_color(&mut self) {
        self.color_match
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
        self.adaptive_color
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
    }

    /// Active dynamic inter-camera color matching mode (`Off` or `Auto`).
    pub fn color_match_mode(&self) -> ColorMatchMode {
        self.color_match
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mode
    }

    /// Enable or disable dynamic inter-camera exposure and color matching dynamically.
    ///
    /// Resets smoothed solver state to identity whenever the mode changes.
    pub fn set_color_match_mode(&mut self, mode: ColorMatchMode) {
        self.color_match
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_mode(mode);
    }

    pub(crate) fn apply_calibration(&mut self, calibration: Calibration) {
        self.calibration = calibration;
        self.color_match
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_calibration();
        self.adaptive_color
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_calibration();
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

    pub(crate) fn has_output_chart_override(&self) -> bool {
        self.output_chart_override.is_some()
    }

    pub(crate) fn set_camera_rotations(&mut self, rotations: &[i32]) -> Result<(), PipelineError> {
        let subsampled = matches!(
            self.input_format,
            InputFormat::Yuv420p | InputFormat::Nv12 | InputFormat::P010
        );
        let new_orientations =
            validate_camera_rotations(&self.stream_layout, rotations, subsampled)
                .map_err(|reason| PipelineError::InvalidConfig { reason })?;
        if self.orientations != new_orientations {
            self.orientations = new_orientations;
            self.reset_temporal_color();
        }
        Ok(())
    }

    pub(crate) fn camera_rotations(&self) -> Vec<i32> {
        self.orientations
            .iter()
            .copied()
            .map(crate::render::orientation_to_rotation)
            .collect()
    }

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
            self.clear_delivery();
            self.viewport_size = ViewportSize { width, height };
        }
        Some((width, height))
    }

    pub(crate) fn plane_views(
        &self,
        stream: usize,
    ) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        let p = self.upload_textures(stream);
        (
            p.y.create_view(&Default::default()),
            p.u.create_view(&Default::default()),
            p.v.create_view(&Default::default()),
        )
    }

    fn chart_for(&self, pose: RenderPose) -> SphericalMap {
        self.output_chart_override
            .unwrap_or(SphericalMap::Perspective(pose))
    }

    /// Stitch one NV12 frame set to tightly packed RGBA bytes.
    pub fn stitch(
        &mut self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        self.stitch_chart_nv12(planes, self.chart_for(pose))
    }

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
                "stitch_chart_nv12() requires NV12 input, got {:?}",
                self.input_format
            )));
        }
        let cmd = self.render_chart_nv12(planes, chart)?;
        let out = readback_rgba_sync(&self.gpu, self.render_target(), Some(cmd))?;
        self.flush_stitch_timestamps();
        Ok(out)
    }

    pub(crate) fn render_chart_nv12(
        &mut self,
        cameras: &[Nv12Planes<'_>],
        chart: SphericalMap,
    ) -> Result<wgpu::CommandBuffer, PipelineError> {
        self.check_inputs(cameras.len(), InputFormat::Nv12)?;
        self.streams.iter_mut().for_each(|s| s.uploaded = None);
        for (cam, d) in cameras.iter().enumerate() {
            upload_nv12_planes(&self.gpu, self.upload_textures(cam), d)?;
        }
        Ok(self.draw_chart(chart, None, self.color, None))
    }

    pub(crate) fn render_frame_set(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
    ) -> Result<wgpu::CommandBuffer, PipelineError> {
        Ok(self.render_frame_set_timed(frames, pose)?.0)
    }

    pub(crate) fn render_frame_set_timed(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
    ) -> Result<(wgpu::CommandBuffer, Duration, Duration), PipelineError> {
        let t0 = Instant::now();
        self.upload_frame_set(frames)?;
        let (upload, t1) = (t0.elapsed(), Instant::now());
        let color = if self.input_format == InputFormat::P010 {
            YuvColor {
                samples: YuvSampleFormat::P010,
                ..self.color
            }
        } else {
            self.color
        };
        Ok((
            self.draw_chart(self.chart_for(pose), None, color, None),
            upload,
            t1.elapsed(),
        ))
    }

    pub(crate) fn render_imported_views(
        &mut self,
        cameras: &[(&wgpu::TextureView, &wgpu::TextureView)],
        pose: RenderPose,
    ) -> Result<wgpu::CommandBuffer, PipelineError> {
        self.check_inputs(cameras.len(), InputFormat::Nv12)?;
        use wgpu::TextureFormat as F;
        let mut camera_samples = Vec::with_capacity(cameras.len());
        for (cam, (&(y, uv), &(w, h))) in cameras
            .iter()
            .zip(&self.stream_layout.stream_sizes)
            .enumerate()
        {
            let (yt, uvt) = (y.texture(), uv.texture());
            let (uv_sz, sample_fmt) = match (yt.format(), uvt.format()) {
                (F::R8Unorm, F::Rg8Unorm) => (Some((w / 2, h / 2)), YuvSampleFormat::Unorm8),
                (F::R16Unorm, F::Rg16Unorm) => (Some((w / 2, h / 2)), YuvSampleFormat::P010),
                (F::NV12, F::NV12) if yt == uvt => (Some((w, h)), YuvSampleFormat::Unorm8),
                (F::P010, F::P010) if yt == uvt => (Some((w, h)), YuvSampleFormat::P010),
                _ => (None, YuvSampleFormat::Unorm8),
            };
            if (yt.width(), yt.height()) != (w, h)
                || uv_sz != Some((uvt.width(), uvt.height()))
                || ![yt, uvt]
                    .into_iter()
                    .all(|t| is_valid_2d(t, wgpu::TextureUsages::TEXTURE_BINDING))
            {
                return Err(PipelineError::InvalidConfig {
                    reason: format!("camera {cam} requires matching {w}x{h} NV12/P010 plane views"),
                });
            }
            camera_samples.push(sample_fmt);
        }
        let dev = self.gpu.device();
        let groups: Vec<_> = cameras
            .iter()
            .map(|&(y, uv)| {
                video_bind_group(
                    dev,
                    &self.texture_layout,
                    &self.sampler,
                    [y, uv, uv],
                    "imported_camera",
                )
            })
            .collect();
        Ok(self.draw_chart(
            self.chart_for(pose),
            Some(&groups),
            self.color,
            Some(&camera_samples),
        ))
    }

    fn upload_frame_set(&mut self, frames: &FrameSet) -> Result<usize, PipelineError> {
        crate::profile_scope!("upload_frame_set");
        frames
            .validate_host_images(&self.stream_layout.stream_sizes)
            .map_err(|reason| PipelineError::InvalidConfig { reason })?;
        let mut uploads = 0;
        match frames {
            FrameSet::Yuv420p(cams) => {
                self.check_inputs(cams.len(), InputFormat::Yuv420p)?;
                for (cam, d) in cams.iter().enumerate() {
                    let id = UploadedImage::Yuv420p(Arc::downgrade(d));
                    if !self.streams[cam].is_same(&id) {
                        self.streams[cam].uploaded = None;
                        upload_yuv420p_planes(
                            &self.gpu,
                            self.upload_textures(cam),
                            &d.y,
                            &d.u,
                            &d.v,
                        )?;
                        self.streams[cam].uploaded = Some(id);
                        uploads += 1;
                    }
                }
            }
            FrameSet::Nv12(cams) => {
                self.check_inputs(cams.len(), InputFormat::Nv12)?;
                for (cam, d) in cams.iter().enumerate() {
                    let id = UploadedImage::Nv12(Arc::downgrade(d));
                    if !self.streams[cam].is_same(&id) {
                        self.streams[cam].uploaded = None;
                        upload_nv12_planes(&self.gpu, self.upload_textures(cam), &d.as_planes())?;
                        self.streams[cam].uploaded = Some(id);
                        uploads += 1;
                    }
                }
            }
            FrameSet::P010(cams) => {
                self.check_inputs(cams.len(), InputFormat::P010)?;
                for (cam, d) in cams.iter().enumerate() {
                    let id = UploadedImage::P010(Arc::downgrade(d));
                    if !self.streams[cam].is_same(&id) {
                        self.streams[cam].uploaded = None;
                        upload_p010_planes(&self.gpu, self.upload_textures(cam), &d.y, &d.uv)?;
                        self.streams[cam].uploaded = Some(id);
                        uploads += 1;
                    }
                }
            }
            #[cfg(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "ios",
                target_os = "windows"
            ))]
            FrameSet::Native(_) => {
                return Err(PipelineError::UnsupportedFrameVariant {
                    reason: "resident frames require their platform render path",
                });
            }
        }
        Ok(uploads)
    }

    fn check_inputs(&self, count: usize, format: InputFormat) -> Result<(), PipelineError> {
        let exp = self.stream_layout.stream_count();
        if count != exp || format != self.input_format {
            return Err(PipelineError::InvalidConfig {
                reason: format!(
                    "expected {exp} {:?} input stream(s), got {count} {format:?}",
                    self.input_format
                ),
            });
        }
        Ok(())
    }

    pub(crate) fn prepare_preview_frame(
        &mut self,
        frames: FrameSet,
        color: YuvColor,
        rotations: &[i32],
    ) -> Result<PreviewFrame, PipelineError> {
        #[cfg(target_os = "linux")]
        let cuda_rotations: Option<Vec<i32>> = match &frames {
            FrameSet::Native(crate::source::NativeFrameSet::Cuda(images)) => {
                Some(images.iter().map(|i| i.cuda_frame().rotation).collect())
            }
            _ => None,
        };
        #[cfg(target_os = "linux")]
        let effective_rotations = cuda_rotations.as_deref().unwrap_or(rotations);
        #[cfg(not(target_os = "linux"))]
        let effective_rotations = rotations;
        validate_camera_rotations(&self.stream_layout, effective_rotations, true)
            .map_err(|reason| PipelineError::InvalidConfig { reason })?;
        self.importer.prepare_preview(
            &self.gpu,
            &self.stream_layout.stream_sizes,
            &self.texture_layout,
            &self.sampler,
            frames,
            color,
            effective_rotations,
        )
    }

    pub(crate) fn create_lookahead_pool(
        &mut self,
        slots: usize,
        pixel_formats: &[GpuPixelFormat],
    ) -> Result<(), String> {
        self.importer.create_lookahead_pool(
            &self.gpu,
            &self.stream_layout.stream_sizes,
            &self.texture_layout,
            &self.sampler,
            slots,
            pixel_formats,
        )
    }

    #[cfg(target_os = "windows")]
    pub(crate) fn bind_d3d11_lookahead_device(
        &mut self,
        device: &reco_interop::d3d11::RetainedD3d11Device,
    ) -> Result<(), String> {
        self.importer.bind_d3d11_lookahead_device(device)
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
        Ok(self
            .encode_draw_chart_bound(self.chart_for(pose), target, Some(frame.id()), |i| {
                frame.camera(i)
            })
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
        let mut encoder =
            self.encode_draw_chart_bound(self.chart_for(pose), None, Some(frame.id()), |i| {
                frame.camera(i)
            });
        let (rt, _) = self.output_target();
        let dst = present_view.texture();
        if dst.format() == rt.format()
            && dst.size() == rt.size()
            && dst.usage().contains(wgpu::TextureUsages::COPY_DST)
        {
            encoder.copy_texture_to_texture(rt.as_image_copy(), dst.as_image_copy(), rt.size());
        } else {
            let (_, blit_pipe) = self.blit_pipeline();
            let mut pass = begin_clear_pass(&mut encoder, "present_blit_pass", present_view);
            pass.set_pipeline(blit_pipe);
            pass.set_bind_group(0, self.blit_bind_group(), &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(encoder.finish())
    }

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
        let (tex_bg, sampling) = frame.lens_camera(device, camera)?;
        let (w, h) = (lens.width as f32, lens.height as f32);
        let active_grade = self.color_grade();
        let graded = !active_grade.is_identity();
        let (grade_gain_contrast, grade_tone_chroma) = active_grade
            .prepare(sampling.color, self.output_color_mode)
            .gpu_params();
        let uniforms = LensPreviewUniforms {
            intrinsics: [
                lens.fx as f32 / w,
                lens.fy as f32 / h,
                lens.cx as f32 / w,
                lens.cy as f32 / h,
            ],
            dist: lens.distortion.map(|d| d as f32),
            flags: sampling.flags(0, self.output_color_mode, graded),
            params: [lens.correction, 0.0, 0.0, 0.0],
            grade_gain_contrast,
            grade_tone_chroma,
        };
        let state = self.lens_preview.get_or_insert_with(|| {
            LensPreviewState::new(device, &self.texture_layout, &self.uniform_layout)
        });
        self.gpu
            .queue()
            .write_buffer(&state.uniform.0, 0, bytemuck::bytes_of(&uniforms));
        let output = create_texture_2d(
            device,
            "lens_preview_output",
            output_size,
            output_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let view = output.create_view(&Default::default());
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lens_preview_encode"),
        });
        let pipeline = state.pipeline(
            device,
            output_format,
            sampling.extended(self.output_color_mode, graded),
            graded,
        );
        {
            let mut pass = begin_clear_pass(&mut enc, "lens_preview_pass", &view);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, tex_bg, &[]);
            pass.set_bind_group(1, &state.uniform.1, &[]);
            pass.draw(0..3, 0..1);
        }
        self.gpu.queue().submit(Some(enc.finish()));
        frame.mark_d3d11_read()?;
        Ok(output)
    }

    pub(crate) fn render_staged_slot(
        &mut self,
        slot: usize,
        pose: RenderPose,
    ) -> Result<wgpu::CommandBuffer, String> {
        let _ = (slot, pose);
        #[cfg(target_os = "linux")]
        {
            let (groups, pixel_formats) = self.importer.vram_slot_for_render(slot)?;
            self.check_inputs(groups.len(), InputFormat::Nv12)
                .map_err(|e| e.to_string())?;
            let camera_samples: Vec<_> = pixel_formats.iter().map(|f| f.sample_format()).collect();
            Ok(self.draw_chart(
                self.chart_for(pose),
                Some(groups),
                self.color,
                Some(&camera_samples),
            ))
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

    pub(crate) fn delivery_matrix_differs(&self, matrix: YuvMatrix) -> bool {
        self.delivery.is_some() && self.delivery_color != YuvColor::delivery(matrix)
    }

    pub(crate) fn set_delivery_matrix(&mut self, matrix: YuvMatrix) {
        let d = YuvColor::delivery(matrix);
        if self.delivery_color != d {
            self.clear_delivery();
            self.delivery_color = d;
        }
    }

    fn clear_delivery(&mut self) {
        #[cfg(feature = "profiling")]
        if let Some(delivery) = self.delivery.as_mut() {
            delivery.flush_timestamps();
            if let Some(cov) = delivery.timestamp_coverage() {
                let acc = self.retired_yuv_timestamps.get_or_insert_default();
                acc.attempted = acc.attempted.saturating_add(cov.attempted);
                acc.collected = acc.collected.saturating_add(cov.collected);
                let uncollected = cov
                    .attempted
                    .saturating_sub(cov.collected.saturating_add(cov.skipped));
                acc.skipped = acc
                    .skipped
                    .saturating_add(cov.skipped)
                    .saturating_add(uncollected);
            }
        }
        self.delivery = None;
    }

    fn delivery_dims(&self) -> (u32, u32) {
        self.delivery_format
            .viewport_dims(self.viewport_size.width, self.viewport_size.height)
    }

    pub(crate) fn prepare_delivery(&mut self) -> Result<(), YuvConvertError> {
        if self.delivery.is_none() {
            let (w, h) = self.delivery_dims();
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
            self.delivery = Some(converter);
        }
        Ok(())
    }

    pub(crate) fn collect_stitch_timestamps(&self) {
        #[cfg(feature = "profiling")]
        collect_stitch_timer(&self.stitch_timer);
    }

    pub(crate) fn flush_stitch_timestamps(&self) {
        #[cfg(feature = "profiling")]
        flush_stitch_timer(&self.stitch_timer);
    }

    #[cfg(feature = "profiling")]
    pub(crate) fn gpu_timestamp_report(&self) -> Option<crate::telemetry::GpuTimestampReport> {
        let stitch = self
            .stitch_timer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(GpuPassTimer::coverage);
        let active_yuv = self
            .delivery
            .as_ref()
            .and_then(YuvConverter::timestamp_coverage);
        let yuv_convert = match (self.retired_yuv_timestamps, active_yuv) {
            (Some(ret), Some(act)) => Some(crate::telemetry::GpuPassTimestampCoverage {
                attempted: ret.attempted.saturating_add(act.attempted),
                collected: ret.collected.saturating_add(act.collected),
                skipped: ret.skipped.saturating_add(act.skipped),
            }),
            (Some(ret), None) => Some(ret),
            (None, Some(act)) => Some(act),
            (None, None) => None,
        };
        (stitch.is_some() || yuv_convert.is_some()).then_some(
            crate::telemetry::GpuTimestampReport {
                stitch,
                yuv_convert,
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn convert_delivery(
        &mut self,
        cmds: wgpu::CommandBuffer,
        pts_us: Option<i64>,
    ) -> Result<Option<OutputFrame<'_>>, YuvConvertError> {
        self.prepare_delivery()?;
        let _ = self.output_target();
        let (dims, fmt) = (self.delivery_dims(), self.delivery_format);
        let rt = &self.render_target.get().expect("initialized").0;
        let converter = self.delivery.as_mut().expect("created");
        let ready = converter.convert_and_readback(&self.gpu, rt, cmds, pts_us);
        #[cfg(feature = "profiling")]
        collect_stitch_timer(&self.stitch_timer);
        Ok(ready?.map(|(d, pts)| delivery_frame(d, dims, fmt, pts)))
    }

    pub(crate) fn convert_delivery_into(
        &mut self,
        cmds: wgpu::CommandBuffer,
        pts_us: Option<i64>,
        make_buf: impl FnOnce(usize) -> Vec<u8>,
    ) -> Result<Option<DeliveryOutput>, YuvConvertError> {
        self.prepare_delivery()?;
        let _ = self.output_target();
        let (dims, format) = (self.delivery_dims(), self.delivery_format);
        let rt = &self.render_target.get().expect("initialized").0;
        let converter = self.delivery.as_mut().expect("created");
        let ready = converter.convert_and_readback_into(&self.gpu, rt, cmds, pts_us, make_buf);
        self.collect_stitch_timestamps();
        Ok(ready?.map(|(data, pts_us)| DeliveryOutput {
            data,
            dims,
            format,
            pts_us,
        }))
    }

    #[cfg(test)]
    pub(crate) fn flush_delivery(&mut self) -> Result<Option<OutputFrame<'_>>, YuvConvertError> {
        let (dims, fmt) = (self.delivery_dims(), self.delivery_format);
        if self.delivery.is_none() {
            self.flush_stitch_timestamps();
            return Ok(None);
        }
        let converter = self.delivery.as_mut().expect("checked above");
        let ready = converter.flush_pending(&self.gpu)?;
        #[cfg(feature = "profiling")]
        if ready.is_none() {
            flush_stitch_timer(&self.stitch_timer);
        } else {
            collect_stitch_timer(&self.stitch_timer);
        }
        Ok(ready.map(|(d, pts)| delivery_frame(d, dims, fmt, pts)))
    }

    pub(crate) fn flush_delivery_into(
        &mut self,
        make_buf: impl FnOnce(usize) -> Vec<u8>,
    ) -> Result<Option<DeliveryOutput>, YuvConvertError> {
        let (dims, format) = (self.delivery_dims(), self.delivery_format);
        let Some(converter) = self.delivery.as_mut() else {
            self.flush_stitch_timestamps();
            return Ok(None);
        };
        let ready = converter.flush_pending_into(&self.gpu, make_buf)?;
        if ready.is_none() {
            self.flush_stitch_timestamps();
        } else {
            self.collect_stitch_timestamps();
        }
        Ok(ready.map(|(data, pts_us)| DeliveryOutput {
            data,
            dims,
            format,
            pts_us,
        }))
    }

    pub(crate) fn discard_delivery(&mut self) {
        self.clear_delivery();
    }

    fn video_pipeline(&self, extended: bool, graded: bool) -> &wgpu::RenderPipeline {
        let slot = match (extended, graded) {
            (false, false) => return &self.video_pipeline,
            (true, false) => 0,
            (false, true) => 1,
            (true, true) => 2,
        };
        self.variant_pipelines[slot].get_or_init(|| {
            fullscreen_pipeline(
                self.gpu.device(),
                "stitch_render_pipeline",
                &self.video_layout,
                &self.video_shader,
                (self.video_program.vs_entry, self.video_program.fs_entry),
                self.output_format,
                Some(self.video_program.blend),
                video_compilation_options(extended, graded),
            )
        })
    }

    fn upload_textures(&self, stream: usize) -> &PlaneTextures {
        let s = &self.streams[stream];
        s.planes.get_or_init(|| {
            use wgpu::TextureFormat::{R8Unorm, R16Unorm, Rg8Unorm, Rg16Unorm, Rgba8Unorm};
            let ((w, h), dev) = (s.size, self.gpu.device());
            let [y, u, v] = match self.input_format {
                InputFormat::Yuv420p => [
                    video_plane(dev, w, h, R8Unorm),
                    video_plane(dev, w / 2, h / 2, R8Unorm),
                    video_plane(dev, w / 2, h / 2, R8Unorm),
                ],
                InputFormat::Nv12 => [
                    video_plane(dev, w, h, R8Unorm),
                    video_plane(dev, w / 2, h / 2, Rg8Unorm),
                    video_plane(dev, 1, 1, R8Unorm),
                ],
                InputFormat::P010 => [
                    video_plane(dev, w, h, R16Unorm),
                    video_plane(dev, w / 2, h / 2, Rg16Unorm),
                    video_plane(dev, 1, 1, R8Unorm),
                ],
                InputFormat::Rgba => [
                    video_plane(dev, w, h, Rgba8Unorm),
                    video_plane(dev, 1, 1, R8Unorm),
                    video_plane(dev, 1, 1, R8Unorm),
                ],
            };
            let views = [&y, &u, &v].map(|t| t.create_view(&Default::default()));
            let bind_group = video_bind_group(
                dev,
                &self.texture_layout,
                &self.sampler,
                views.each_ref(),
                "uploaded_camera",
            );
            PlaneTextures {
                y,
                u,
                v,
                bind_group,
            }
        })
    }

    fn output_target(&self) -> &(wgpu::Texture, wgpu::TextureView) {
        self.render_target.get_or_init(|| {
            let tex = create_texture_2d(
                self.gpu.device(),
                "render_target",
                (self.viewport_size.width, self.viewport_size.height),
                self.output_format,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let view = tex.create_view(&Default::default());
            (tex, view)
        })
    }

    fn validate_target(&self, view: &wgpu::TextureView) -> Result<(), PipelineError> {
        let t = view.texture();
        if (t.width(), t.height()) != self.output_dims()
            || !is_valid_2d(t, wgpu::TextureUsages::RENDER_ATTACHMENT)
            || crate::render::strip_srgb(t.format())
                != crate::render::strip_srgb(self.output_format)
        {
            return Err(PipelineError::InvalidConfig {
                reason: "render target must match the configured viewport and output format".into(),
            });
        }
        Ok(())
    }

    fn draw_chart(
        &self,
        chart: SphericalMap,
        groups: Option<&[wgpu::BindGroup]>,
        color: YuvColor,
        camera_samples: Option<&[YuvSampleFormat]>,
    ) -> wgpu::CommandBuffer {
        self.encode_draw_chart_bound(chart, None, None, |i| {
            let g = groups.map_or_else(|| &self.upload_textures(i).bind_group, |gs| &gs[i]);
            let samples = camera_samples
                .and_then(|s| s.get(i).copied())
                .unwrap_or(color.samples);
            let samp = VideoSampling {
                format: self.input_format,
                orientation: self.orientations.get(i).copied().unwrap_or(0),
                color: YuvColor { samples, ..color },
            };
            (g, samp)
        })
        .finish()
    }

    fn camera_uv(&self, idx: usize, ori: u32) -> (usize, [f32; 4], [f32; 4]) {
        let b = self
            .stream_layout
            .cameras
            .get(idx)
            .copied()
            .unwrap_or(CameraBinding {
                stream: idx.min(self.streams.len() - 1),
                rect: None,
            });
        let s = b.stream.min(self.streams.len() - 1);
        let (w, h) = self
            .stream_layout
            .stream_sizes
            .get(s)
            .copied()
            .unwrap_or((1, 1));
        let (xf, cl) = b.gpu_uv_transform(displayed_stream_size((w, h), ori));
        (s, xf, cl)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_sample_gather<'a>(
        &self,
        res: &mut GpuSampleGatherResources,
        camera_ranges: &[(usize, usize)],
        total_slots: usize,
        active_cams: usize,
        generation: u64,
        sync_warm_start: bool,
        include_color_meta: bool,
        camera: &impl Fn(usize) -> (&'a wgpu::BindGroup, VideoSampling),
    ) -> Option<Vec<[f32; 4]>> {
        let dev = self.gpu.device();
        let queue = self.gpu.queue();
        let mut need_std = false;
        let mut need_ext = false;
        let mut dispatches: [Option<(usize, bool, u32)>;
            crate::projection::camera_rig::MAX_GPU_CAMERAS] = [None; 4];

        for (i, slot) in dispatches.iter_mut().enumerate().take(active_cams) {
            let (_, count) = camera_ranges[i];
            if count == 0 {
                continue;
            }
            let s = self.stream_layout.camera_stream(i);
            let samp = camera(s).1;
            let extended = samp.extended(OutputColorMode::Passthrough, include_color_meta);
            if extended {
                need_ext = true;
            } else {
                need_std = true;
            }
            *slot = Some((s, extended, (count as u32).div_ceil(64)));
        }

        if res.pending.is_some() {
            if sync_warm_start {
                res.pending = None;
                if !self.gpu.is_device_lost() {
                    res.staging_buffer = create_gather_staging(dev, res.label, res.staging_bytes);
                }
            } else {
                return None;
            }
        }
        if self.gpu.is_device_lost() {
            return None;
        }

        res.ensure_pipelines(dev, need_std, need_ext);
        for (i, slot) in dispatches.iter().enumerate().take(active_cams) {
            if let Some(&(s, _, _)) = slot.as_ref() {
                let samp = camera(s).1;
                let (_, uv_xform, uv_clamp) = self.camera_uv(i, samp.orientation);
                let (base, count) = camera_ranges[i];
                let u = SampleGatherUniforms {
                    flags: samp.flags(i as u32, OutputColorMode::Passthrough, include_color_meta),
                    uv_xform,
                    uv_clamp,
                    range: [base as u32, count as u32, 0, 0],
                };
                queue.write_buffer(&res.uniform_bufs[i], 0, bytemuck::bytes_of(&u));
            }
        }

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(res.label),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(res.label),
                timestamp_writes: None,
            });
            for (i, slot) in dispatches.iter().enumerate().take(active_cams) {
                if let Some(&(s, extended, groups_x)) = slot.as_ref() {
                    let pipe = res.pipelines[usize::from(extended)]
                        .as_ref()
                        .expect("pipeline ensured");
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, camera(s).0, &[]);
                    pass.set_bind_group(1, &res.camera_bgs[i], &[]);
                    pass.dispatch_workgroups(groups_x, 1, 1);
                }
            }
        }
        enc.copy_buffer_to_buffer(
            &res.out_buffer,
            0,
            &res.staging_buffer,
            0,
            res.staging_bytes as u64,
        );
        let submission = queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        res.staging_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });

        let expected_bytes = total_slots * std::mem::size_of::<[f32; 4]>();
        let can_sync_poll = !cfg!(target_arch = "wasm32")
            && self.gpu.adapter().get_info().backend != wgpu::Backend::BrowserWebGpu;
        if sync_warm_start && can_sync_poll {
            let poll_ok = !self.gpu.is_device_lost()
                && dev
                    .poll(wgpu::PollType::Wait {
                        submission_index: Some(submission),
                        timeout: None,
                    })
                    .is_ok();
            let map_ok = poll_ok && matches!(rx.recv(), Ok(Ok(())));
            let mut gathered = None;
            if map_ok && !self.gpu.is_device_lost() {
                let mapped = res.staging_buffer.slice(..).get_mapped_range();
                if mapped.len() == res.staging_bytes && res.staging_bytes == expected_bytes {
                    gathered = Some(bytemuck::cast_slice::<u8, [f32; 4]>(&mapped).to_vec());
                }
                drop(mapped);
                if !self.gpu.is_device_lost() {
                    res.staging_buffer.unmap();
                }
            } else if !self.gpu.is_device_lost() {
                res.staging_buffer = create_gather_staging(dev, res.label, res.staging_bytes);
            }
            gathered
        } else {
            res.pending = Some(PendingGatherReadback { rx, generation });
            None
        }
    }

    fn prepare_color_match<'a>(
        &self,
        rig: &crate::projection::CameraRig,
        cam_count: usize,
        preview_frame_id: Option<u64>,
        camera: &impl Fn(usize) -> (&'a wgpu::BindGroup, VideoSampling),
    ) -> [CameraColorTransform; crate::projection::camera_rig::MAX_GPU_CAMERAS] {
        let mut guard = self.color_match.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut *guard;
        if state.mode == ColorMatchMode::Off || cam_count < 2 {
            return [CameraColorTransform::IDENTITY;
                crate::projection::camera_rig::MAX_GPU_CAMERAS];
        }

        let key_hit = state.cached_key.as_ref().is_some_and(|(cams, lenses, fr)| {
            *cams == rig.cameras
                && *lenses == self.calibration.lenses
                && *fr == self.calibration.framing
        });
        if !key_hit {
            state.table = OverlapTable::from_calibration(&self.calibration);
            state.cached_key = Some((
                rig.cameras.clone(),
                self.calibration.lenses.clone(),
                self.calibration.framing,
            ));
            state.cached_sampling = [None; crate::projection::camera_rig::MAX_GPU_CAMERAS];
            state.unsupported_logged = false;
            state.solver = ColorMatchSolver::new(state.table.cam_count());
            state.reset();
            if state.table.is_empty() {
                state.gpu = None;
            } else if let Err(reason) = compute_gather_supported(
                self.gpu.device(),
                state.table.camera_ranges(),
                state.table.total_slots(),
            ) {
                state.gpu = None;
                if !state.unsupported_logged {
                    log::warn!(
                        "Dynamic GPU color matching unavailable on this adapter ({reason}); using identity"
                    );
                    state.unsupported_logged = true;
                }
                return [CameraColorTransform::IDENTITY;
                    crate::projection::camera_rig::MAX_GPU_CAMERAS];
            } else if let Some(res) = state.gpu.as_mut() {
                res.rebuild_table(self.gpu.device(), state.table.sample_uvs());
            }
        }

        if state.table.is_empty() {
            return [CameraColorTransform::IDENTITY;
                crate::projection::camera_rig::MAX_GPU_CAMERAS];
        }

        // Prepared preview frames can supply per-frame color/rotation/layout
        // independently of executor setters; reset EMA + generation on change.
        let active_cams = cam_count.min(state.table.camera_ranges().len());
        let mut effective_sampling = [None; crate::projection::camera_rig::MAX_GPU_CAMERAS];
        for (i, slot) in effective_sampling.iter_mut().enumerate().take(active_cams) {
            let s = self.stream_layout.camera_stream(i);
            let samp = camera(s).1;
            *slot = Some((samp.color, samp.orientation, samp.format as u32));
        }
        if state.cached_sampling != effective_sampling {
            state.cached_sampling = effective_sampling;
            state.reset();
        }

        if state.gpu.is_none() {
            if let Err(reason) = compute_gather_supported(
                self.gpu.device(),
                state.table.camera_ranges(),
                state.table.total_slots(),
            ) {
                if !state.unsupported_logged {
                    log::warn!(
                        "Dynamic GPU color matching unavailable on this adapter ({reason}); using identity"
                    );
                    state.unsupported_logged = true;
                }
                return [CameraColorTransform::IDENTITY;
                    crate::projection::camera_rig::MAX_GPU_CAMERAS];
            }
            state.gpu = Some(GpuSampleGatherResources::new(
                self.gpu.device(),
                &self.texture_layout,
                "color_match_gather",
                COLOR_MATCH_GATHER_WGSL,
                state.table.sample_uvs(),
            ));
        }

        // Complete any ready async staging readback before deciding whether to dispatch again.
        state.poll_pending(&self.gpu);

        // Redrawing the same prepared preview frame (e.g. panning while paused) must not
        // advance the gather cadence or re-incorporate the same frame into the EMA.
        if preview_frame_id.is_some() && preview_frame_id == state.last_preview_frame_id {
            return state.transforms_array();
        }

        let sync_warm_start = !state.warm_started;
        let periodic_due = state.warm_started && state.frames_since_gather >= state.update_interval;
        if !sync_warm_start && !periodic_due {
            state.last_preview_frame_id = preview_frame_id;
            state.frames_since_gather = state.frames_since_gather.saturating_add(1);
            return state.transforms_array();
        }

        let generation = state.generation;
        let total_slots = state.table.total_slots();
        let camera_ranges: [(usize, usize); crate::projection::camera_rig::MAX_GPU_CAMERAS] =
            std::array::from_fn(|i| {
                state
                    .table
                    .camera_ranges()
                    .get(i)
                    .copied()
                    .unwrap_or((0, 0))
            });

        let Some(res) = state.gpu.as_mut() else {
            return state.transforms_array();
        };
        if !sync_warm_start && res.pending.is_some() {
            return state.transforms_array();
        }
        state.last_preview_frame_id = preview_frame_id;
        let gathered = self.dispatch_sample_gather(
            res,
            &camera_ranges,
            total_slots,
            active_cams,
            generation,
            sync_warm_start,
            false,
            camera,
        );
        if !self.gpu.is_device_lost() {
            state.warm_started = true;
            state.frames_since_gather = 0;
            if let Some(samples) = gathered {
                let table = &state.table;
                let solver = &mut state.solver;
                solver.update_from_samples(table, &samples);
            }
        }
        state.transforms_array()
    }

    fn prepare_adaptive_color<'a>(
        &self,
        cam_count: usize,
        preview_frame_id: Option<u64>,
        camera: &impl Fn(usize) -> (&'a wgpu::BindGroup, VideoSampling),
    ) -> ColorGrade {
        let mut guard = self
            .adaptive_color
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let state = &mut *guard;
        match state.mode {
            ColorGradeMode::Static(grade) => return grade,
            ColorGradeMode::Auto => {}
        }

        let key_hit = state.cached_key.as_ref().is_some_and(|(proj, lenses, fr)| {
            *proj == self.calibration.projection
                && *lenses == self.calibration.lenses
                && *fr == self.calibration.framing
        });
        if !key_hit {
            state.table = SceneSampleTable::from_calibration(&self.calibration);
            state.cached_key = Some((
                self.calibration.projection.clone(),
                self.calibration.lenses.clone(),
                self.calibration.framing,
            ));
            state.cached_sampling = [None; crate::projection::camera_rig::MAX_GPU_CAMERAS];
            state.unsupported_logged = false;
            state.reset();
            if state.table.is_empty() {
                state.gpu = None;
            } else if let Err(reason) = compute_gather_supported(
                self.gpu.device(),
                state.table.camera_ranges(),
                state.table.total_slots(),
            ) {
                state.gpu = None;
                if !state.unsupported_logged {
                    log::warn!(
                        "Adaptive GPU color grading unavailable on this adapter ({reason}); using identity"
                    );
                    state.unsupported_logged = true;
                }
                return ColorGrade::IDENTITY;
            } else if let Some(res) = state.gpu.as_mut() {
                res.rebuild_table(self.gpu.device(), state.table.sample_uvs());
            }
        }

        if state.table.is_empty() {
            return ColorGrade::IDENTITY;
        }

        // Prepared preview frames can supply per-frame color/rotation/layout
        // independently of executor setters; reset EMA + generation on change.
        let active_cams = cam_count
            .min(state.table.camera_ranges().len())
            .min(crate::projection::camera_rig::MAX_GPU_CAMERAS);
        let mut effective_sampling = [None; crate::projection::camera_rig::MAX_GPU_CAMERAS];
        for (i, slot) in effective_sampling.iter_mut().enumerate().take(active_cams) {
            let s = self.stream_layout.camera_stream(i);
            let samp = camera(s).1;
            *slot = Some((samp.color, samp.orientation, samp.format as u32));
        }
        if state.cached_sampling != effective_sampling {
            state.cached_sampling = effective_sampling;
            state.reset();
        }

        if state.gpu.is_none() {
            if let Err(reason) = compute_gather_supported(
                self.gpu.device(),
                state.table.camera_ranges(),
                state.table.total_slots(),
            ) {
                if !state.unsupported_logged {
                    log::warn!(
                        "Adaptive GPU color grading unavailable on this adapter ({reason}); using identity"
                    );
                    state.unsupported_logged = true;
                }
                return ColorGrade::IDENTITY;
            }
            state.gpu = Some(GpuSampleGatherResources::new(
                self.gpu.device(),
                &self.texture_layout,
                "scene_lighting_gather",
                SCENE_LIGHTING_GATHER_WGSL,
                state.table.sample_uvs(),
            ));
        }

        state.poll_pending(&self.gpu);

        // Redrawing the same prepared preview frame (e.g. panning while paused) must not
        // advance the gather cadence or re-incorporate the same frame into the EMA.
        if preview_frame_id.is_some() && preview_frame_id == state.last_preview_frame_id {
            return state.controller.grade();
        }

        // Block synchronously at most once on the very first frame; if frame 0 is rejected
        // (e.g. all-black fade-in), retry asynchronously on subsequent frames until an
        // initial valid estimate is established, then settle into the periodic cadence.
        let sync_warm_start = !state.initial_sync_attempted;
        let retry_until_estimate = !state.controller.has_estimate();
        let periodic_due = state.frames_since_gather >= state.update_interval;
        if !sync_warm_start && !retry_until_estimate && !periodic_due {
            state.last_preview_frame_id = preview_frame_id;
            state.frames_since_gather = state.frames_since_gather.saturating_add(1);
            return state.controller.grade();
        }

        let generation = state.generation;
        let total_slots = state.table.total_slots();
        let camera_ranges: [(usize, usize); crate::projection::camera_rig::MAX_GPU_CAMERAS] =
            std::array::from_fn(|i| {
                state
                    .table
                    .camera_ranges()
                    .get(i)
                    .copied()
                    .unwrap_or((0, 0))
            });

        let Some(res) = state.gpu.as_mut() else {
            return state.controller.grade();
        };
        if !sync_warm_start && res.pending.is_some() {
            return state.controller.grade();
        }
        state.last_preview_frame_id = preview_frame_id;
        let gathered = self.dispatch_sample_gather(
            res,
            &camera_ranges,
            total_slots,
            active_cams,
            generation,
            sync_warm_start,
            true,
            camera,
        );
        if !self.gpu.is_device_lost() {
            state.initial_sync_attempted = true;
            state.frames_since_gather = 0;
            if let Some(samples) = gathered {
                let table = &state.table;
                let controller = &mut state.controller;
                controller.update_from_samples(table, &samples);
            }
        }
        state.controller.grade()
    }

    fn encode_draw_chart_bound<'a>(
        &self,
        chart: SphericalMap,
        target_view: Option<&wgpu::TextureView>,
        preview_frame_id: Option<u64>,
        camera: impl Fn(usize) -> (&'a wgpu::BindGroup, VideoSampling),
    ) -> wgpu::CommandEncoder {
        let aspect = f64::from(self.viewport_size.width) / f64::from(self.viewport_size.height);
        let target_view = target_view.unwrap_or_else(|| &self.output_target().1);
        let (draw_count, graded) = if chart.validate().is_err() {
            (0, false)
        } else if let Projection::CameraRig(rig) = &self.calibration.projection {
            let (cam_count, cams_gpu) = {
                let mut g = self.rig_cache.lock().unwrap_or_else(|e| e.into_inner());
                let hit = g.as_ref().is_some_and(|c| {
                    c.cameras == rig.cameras
                        && c.lenses == self.calibration.lenses
                        && c.framing == self.calibration.framing
                });
                if !hit {
                    let (cam_count, cams) =
                        rig.build_rig_cams_gpu(&self.calibration.lenses, &self.calibration.framing);
                    *g = Some(CachedRigGpu {
                        cameras: rig.cameras.clone(),
                        lenses: self.calibration.lenses.clone(),
                        framing: self.calibration.framing,
                        cam_count,
                        cams,
                    });
                }
                let c = g.as_ref().expect("populated");
                (c.cam_count, c.cams)
            };
            let (n, chart_u) = (
                cam_count.min(self.uniform_slots.len()),
                chart.gpu_uniforms(aspect),
            );
            let active_grade = self.prepare_adaptive_color(n, preview_frame_id, &camera);
            let graded = !active_grade.is_identity();
            let color_transforms = self.prepare_color_match(rig, n, preview_frame_id, &camera);
            for (i, (buf, _)) in self.uniform_slots.iter().take(n).enumerate() {
                let s = self.stream_layout.camera_stream(i);
                let samp = camera(s).1;
                let (grade_gain_contrast, grade_tone_chroma) = active_grade
                    .prepare(samp.color, self.output_color_mode)
                    .gpu_params();
                let (_, uv_xform, uv_clamp) = self.camera_uv(i, samp.orientation);
                let u = crate::projection::camera_rig::CameraRigUniforms::for_camera(
                    chart_u,
                    i,
                    n,
                    rig.blend_width_rad,
                    self.show_seam_line,
                    color_transforms[i].scale_vec4(),
                    color_transforms[i].offset_vec4(),
                    grade_gain_contrast,
                    grade_tone_chroma,
                    samp.flags(i as u32, self.output_color_mode, graded),
                    uv_xform,
                    uv_clamp,
                    cams_gpu,
                );
                self.gpu
                    .queue()
                    .write_buffer(buf, 0, bytemuck::bytes_of(&u));
            }
            (n, graded)
        } else {
            let in_map = self.calibration.projection.mono_map().expect("mono");
            let active_grade = self.prepare_adaptive_color(1, preview_frame_id, &camera);
            let graded = !active_grade.is_identity();
            let samp = camera(self.stream_layout.camera_stream(0)).1;
            let (grade_gain_contrast, grade_tone_chroma) = active_grade
                .prepare(samp.color, self.output_color_mode)
                .gpu_params();
            let (_, uv_xform, uv_clamp) = self.camera_uv(0, samp.orientation);
            let u = in_map.mono_gpu_uniforms(
                &self.calibration.framing,
                chart,
                aspect,
                [1.0, 1.0, 1.0, 0.0],
                [0.0; 4],
                grade_gain_contrast,
                grade_tone_chroma,
                samp.flags(0, self.output_color_mode, graded),
                uv_xform,
                uv_clamp,
            );
            self.gpu
                .queue()
                .write_buffer(&self.uniform_slots[0].0, 0, bytemuck::bytes_of(&u));
            (1, graded)
        };

        let mut enc = self
            .gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stitch_frame"),
            });
        let pipeline = self.video_pipeline(
            (0..self.streams.len()).any(|i| camera(i).1.extended(self.output_color_mode, graded)),
            graded,
        );
        #[cfg(feature = "profiling")]
        {
            let mut timer_guard = self.stitch_timer.lock().unwrap_or_else(|e| e.into_inner());
            let ts_slot = timer_guard.as_mut().and_then(GpuPassTimer::try_begin_slot);
            {
                let timestamp_writes = ts_slot
                    .and_then(|s| timer_guard.as_ref().map(|t| t.render_timestamp_writes(s)));
                let mut pass = begin_clear_pass_with_timestamps(
                    &mut enc,
                    "stitch_pass",
                    target_view,
                    timestamp_writes,
                );
                pass.set_pipeline(pipeline);
                for i in 0..draw_count {
                    let s = self.stream_layout.camera_stream(i);
                    pass.set_bind_group(0, camera(s).0, &[]);
                    pass.set_bind_group(1, &self.uniform_slots[i].1, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            if let Some(timer) = timer_guard.as_mut() {
                timer.finish_pass(&mut enc, ts_slot);
            }
        }
        #[cfg(not(feature = "profiling"))]
        {
            let mut pass = begin_clear_pass(&mut enc, "stitch_pass", target_view);
            pass.set_pipeline(pipeline);
            for i in 0..draw_count {
                let s = self.stream_layout.camera_stream(i);
                pass.set_bind_group(0, camera(s).0, &[]);
                pass.set_bind_group(1, &self.uniform_slots[i].1, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        enc
    }

    fn blit_pipeline(&self) -> &(wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        self.blit_pipeline.get_or_init(|| {
            let dev = self.gpu.device();
            let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
            let shader = wgsl_module(dev, "present_blit_shader", BLIT_WGSL);
            let pl = pipeline_layout(dev, "present_blit_pipeline_layout", &[&layout]);
            let pipe = fullscreen_pipeline(
                dev,
                "present_blit_pipeline",
                &pl,
                &shader,
                ("vs_blit", "fs_blit"),
                self.output_format,
                None,
                Default::default(),
            );
            (layout, pipe)
        })
    }

    fn blit_bind_group(&self) -> &wgpu::BindGroup {
        self.blit_bind_group.get_or_init(|| {
            let ((layout, _), (_, view)) = (self.blit_pipeline(), self.output_target());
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

impl StreamUpload {
    fn is_same(&self, id: &UploadedImage) -> bool {
        match (&self.uploaded, id) {
            (Some(UploadedImage::Yuv420p(a)), UploadedImage::Yuv420p(b)) => a.ptr_eq(b),
            (Some(UploadedImage::Nv12(a)), UploadedImage::Nv12(b)) => a.ptr_eq(b),
            (Some(UploadedImage::P010(a)), UploadedImage::P010(b)) => a.ptr_eq(b),
            _ => false,
        }
    }
}

fn is_valid_2d(t: &wgpu::Texture, usage: wgpu::TextureUsages) -> bool {
    t.dimension() == wgpu::TextureDimension::D2
        && t.depth_or_array_layers() == 1
        && t.mip_level_count() == 1
        && t.sample_count() == 1
        && t.usage().contains(usage)
}

fn wgsl_module(dev: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ShaderModule {
    dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    })
}

fn pipeline_layout(
    dev: &wgpu::Device,
    label: &str,
    bind_group_layouts: &[&wgpu::BindGroupLayout],
) -> wgpu::PipelineLayout {
    dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts,
        immediate_size: 0,
    })
}

fn uniform_slot(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    size: usize,
    label: &str,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    (buffer, group)
}

#[allow(clippy::too_many_arguments)]
fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    (vs_entry, fs_entry): (&str, &str),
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
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn begin_clear_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &str,
    view: &'a wgpu::TextureView,
) -> wgpu::RenderPass<'a> {
    begin_clear_pass_with_timestamps(encoder, label, view, None)
}

fn begin_clear_pass_with_timestamps<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    label: &str,
    view: &'a wgpu::TextureView,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'a>>,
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
        timestamp_writes,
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

fn upload_nv12_planes(
    gpu: &GpuContext,
    p: &PlaneTextures,
    planes: &Nv12Planes<'_>,
) -> Result<(), PipelineError> {
    let (w, h) = (p.y.width(), p.y.height());
    planes.validate((w, h)).map_err(|err| match err {
        StitchError::FrameSizeMismatch { expected, actual } => {
            PipelineError::Render(RenderError::FrameSizeMismatch { expected, actual })
        }
        StitchError::InvalidConfig(reason) => PipelineError::InvalidConfig { reason },
        other => PipelineError::InvalidConfig {
            reason: other.to_string(),
        },
    })?;
    write_video_plane(gpu, &p.y, planes.y, planes.y_stride as u32);
    write_video_plane(gpu, &p.u, planes.uv, planes.uv_stride as u32);
    Ok(())
}

fn upload_yuv420p_planes(
    gpu: &GpuContext,
    p: &PlaneTextures,
    y: &[u8],
    u: &[u8],
    v: &[u8],
) -> Result<(), RenderError> {
    let ((w, h), (uw, uh)) = (
        (p.y.width(), p.y.height()),
        (p.y.width() / 2, p.y.height() / 2),
    );
    let check = |actual, expected| {
        (actual == expected)
            .then_some(())
            .ok_or(RenderError::FrameSizeMismatch { expected, actual })
    };
    check(y.len(), (w * h) as usize)?;
    check(u.len(), (uw * uh) as usize)?;
    check(v.len(), (uw * uh) as usize)?;
    write_video_plane(gpu, &p.y, y, w);
    write_video_plane(gpu, &p.u, u, uw);
    write_video_plane(gpu, &p.v, v, uw);
    Ok(())
}

fn upload_p010_planes(
    gpu: &GpuContext,
    p: &PlaneTextures,
    y: &[u16],
    uv: &[u16],
) -> Result<(), RenderError> {
    let ((w, h), (uw, uh)) = (
        (p.y.width(), p.y.height()),
        (p.y.width() / 2, p.y.height() / 2),
    );
    let check = |actual, expected| {
        (actual == expected)
            .then_some(())
            .ok_or(RenderError::FrameSizeMismatch { expected, actual })
    };
    let y_bytes = bytemuck::cast_slice(y);
    let uv_bytes = bytemuck::cast_slice(uv);
    check(y_bytes.len(), (w * h * 2) as usize)?;
    check(uv_bytes.len(), (uw * uh * 4) as usize)?;
    write_video_plane(gpu, &p.y, y_bytes, w * 2);
    write_video_plane(gpu, &p.u, uv_bytes, uw * 4);
    Ok(())
}

#[cfg(feature = "profiling")]
impl Drop for GpuExecutor {
    fn drop(&mut self) {
        self.flush_stitch_timestamps();
        if let Some(delivery) = self.delivery.as_mut() {
            delivery.flush_timestamps();
        }
    }
}

#[cfg(feature = "profiling")]
fn collect_stitch_timer(timer: &Mutex<Option<GpuPassTimer<8>>>) {
    if let Some(t) = timer.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let _ = t.collect_ready();
    }
}

#[cfg(feature = "profiling")]
fn flush_stitch_timer(timer: &Mutex<Option<GpuPassTimer<8>>>) {
    if let Some(t) = timer.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let _ = t.flush_ready();
    }
}

#[cfg(test)]
fn delivery_frame<'a>(
    data: &'a [u8],
    (width, height): (u32, u32),
    format: DeliveryFormat,
    pts_us: Option<i64>,
) -> OutputFrame<'a> {
    OutputFrame {
        data,
        width,
        height,
        format: format.pixel_format(),
        pts_us,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stitch::test_support::{calib, gpu_or_skip, gpu_with_test_limits, vp};

    fn mk_exec(
        gpu: &GpuContext,
        cal: Calibration,
        v: (u32, u32),
        sizes: Vec<(u32, u32)>,
        fmt: InputFormat,
    ) -> GpuExecutor {
        let mut cfg = GpuExecutorConfig::new(cal, sizes, fmt);
        cfg.viewport_size = vp(v.0, v.1);
        GpuExecutor::new(gpu.clone(), cfg).unwrap()
    }

    fn flat_stereo(gpu: &GpuContext, fmt: InputFormat) -> GpuExecutor {
        let cal = Calibration::new(
            vec![Lens::flat(64, 32); 2],
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        mk_exec(gpu, cal, (64, 32), vec![(64, 32); 2], fmt)
    }

    fn yuv_plane(size: (u32, u32), y: Vec<u8>) -> Arc<Yuv420pData> {
        let c = vec![128; (size.0 * size.1 / 4) as usize];
        Arc::new(Yuv420pData {
            size,
            y,
            u: c.clone(),
            v: c,
        })
    }

    fn test_frames(fmt: InputFormat, v: u8) -> FrameSet {
        if fmt == InputFormat::Yuv420p {
            FrameSet::Yuv420p((0..2).map(|_| yuv_plane((64, 32), vec![v; 2048])).collect())
        } else {
            let mk = |_| Arc::new(Nv12Data::new((64, 32), vec![v; 2048], vec![128; 1024]).unwrap());
            FrameSet::Nv12((0..2).map(mk).collect())
        }
    }

    fn readback(exec: &GpuExecutor, cmd: wgpu::CommandBuffer) -> Vec<u8> {
        readback_rgba_sync(&exec.gpu, exec.render_target(), Some(cmd)).unwrap()
    }

    fn landmark_center(
        exec: &mut GpuExecutor,
        src: (u32, u32),
        out: (u32, u32),
        lens: &Lens,
        (sx, sy): (i32, i32),
        r: i32,
    ) -> (Vec<u8>, f64, [f64; 2]) {
        let (sw, sh) = src;
        let mut y = vec![16u8; (sw * sh) as usize];
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    y[((sy + dy) as u32 * sw + (sx + dx) as u32) as usize] = 235;
                }
            }
        }
        let f = exec
            .prepare_preview_frame(
                FrameSet::Yuv420p(vec![yuv_plane(src, y)]),
                Default::default(),
                &[0; 2],
            )
            .unwrap();
        let tex = exec
            .render_lens_preview(&f, 0, out, lens, wgpu::TextureFormat::Rgba8Unorm)
            .unwrap();
        let rgba = readback_rgba_sync(&exec.gpu, &tex, None).unwrap();
        let (mut w, mut ctr) = (0.0, [0.0, 0.0]);
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            let v = f64::from(px[0].saturating_sub(32));
            w += v;
            ctr[0] += (i % out.0 as usize) as f64 * v;
            ctr[1] += (i / out.0 as usize) as f64 * v;
        }
        (rgba, w, [ctr[0] / w, ctr[1] / w])
    }

    #[test]
    fn lazy_output_host_upload_mutation_color_vectors_and_device_limits() {
        use crate::render::color::tests::{P010_VECTORS, RGB_PATCHES, vectors};
        let Some(gpu) = gpu_or_skip() else { return };

        let mut exec = mk_exec(
            &gpu,
            calib(64, 32),
            (80, 48),
            vec![(64, 32); 2],
            InputFormat::Nv12,
        );
        assert!(
            exec.render_target.get().is_none()
                && exec.resize(48, 80) == Some((48, 80))
                && exec.render_target.get().is_none()
        );
        let retained = exec.render_target().clone();
        assert!(exec.resize(48, 80) == Some((48, 80)) && exec.render_target() == &retained);
        assert!(
            exec.resize(128, 72) == Some((128, 72))
                && exec.render_target.get().is_none()
                && exec.render_target() != &retained
        );
        assert_eq!(
            (
                std::mem::size_of::<LensPreviewUniforms>(),
                std::mem::size_of::<crate::projection::spherical_map::GpuSphericalMap>(),
                std::mem::size_of::<crate::projection::camera_rig::CameraRigUniforms>(),
                std::mem::size_of::<crate::projection::spherical_map::MonoSurfaceUniforms>(),
            ),
            (96, 96, 688, 352),
        );

        let p0 = RenderPose::default();
        for fmt in [InputFormat::Yuv420p, InputFormat::Nv12] {
            let mut ex = flat_stereo(&gpu, fmt);
            let mut input = test_frames(fmt, 90);
            assert_eq!(
                (
                    ex.upload_frame_set(&input).unwrap(),
                    ex.upload_frame_set(&input).unwrap()
                ),
                (2, 0)
            );
            let orig = {
                let c = ex.render_frame_set(&input, p0).unwrap();
                readback(&ex, c)
            };
            if let FrameSet::Nv12(cams) = test_frames(fmt, 180) {
                let (l, r) = (cams[0].as_planes(), cams[1].as_planes());
                let c = ex
                    .render_chart_nv12(&[l, r], SphericalMap::Perspective(p0))
                    .unwrap();
                assert!(
                    ex.streams.iter().all(|s| s.uploaded.is_none()) && readback(&ex, c) != orig
                );
                assert!(
                    ex.render_chart_nv12(
                        &[l, Nv12Planes { uv: &[], ..r }],
                        SphericalMap::Perspective(p0)
                    )
                    .is_err()
                );
                assert_eq!(ex.upload_frame_set(&input).unwrap(), 2);
            }
            match &mut input {
                FrameSet::Yuv420p(c) => Arc::make_mut(&mut c[1]).y.fill(160),
                FrameSet::Nv12(c) => {
                    c[1] = Arc::new(
                        Nv12Data::new((64, 32), vec![160; 2048], vec![128; 1024]).unwrap(),
                    );
                }
                FrameSet::P010(_) => unreachable!(),
                #[cfg(any(
                    target_os = "linux",
                    target_os = "macos",
                    target_os = "ios",
                    target_os = "windows"
                ))]
                FrameSet::Native(_) => unreachable!(),
            }
            assert_eq!(ex.upload_frame_set(&input).unwrap(), 1);
            let ch = {
                let c = ex.render_frame_set(&input, p0).unwrap();
                readback(&ex, c)
            };
            assert_ne!(ch, orig);
            drop(input);
            assert!(ex.streams.iter().all(|s| matches!(
                &s.uploaded,
                Some(UploadedImage::Yuv420p(w)) if w.upgrade().is_none()
            ) || matches!(
                &s.uploaded,
                Some(UploadedImage::Nv12(w)) if w.upgrade().is_none()
            )));
        }

        let mut ex = flat_stereo(&gpu, InputFormat::Nv12);
        let ctr = (16 * 64 + 32) * 4;
        let close = |px: &[u8], rgb: [u8; 3]| {
            px[ctr..ctr + 3]
                .iter()
                .zip(rgb)
                .all(|(&a, b)| a.abs_diff(b) <= 2)
        };
        for (color, codes) in vectors() {
            ex.set_source_color(color);
            for ([y, cb, cr], rgb) in codes.into_iter().zip(RGB_PATCHES) {
                let (yp, uvp) = ([y; 2048], [cb, cr].repeat(512));
                let c = ex
                    .render_chart_nv12(
                        &[Nv12Planes::packed(64, &yp, &uvp); 2],
                        SphericalMap::Perspective(p0),
                    )
                    .unwrap();
                assert!(close(&readback(&ex, c), rgb));
            }
        }
        if gpu
            .device()
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            let (yp, uvp) = (
                video_plane(gpu.device(), 64, 32, wgpu::TextureFormat::R16Unorm),
                video_plane(gpu.device(), 32, 16, wgpu::TextureFormat::Rg16Unorm),
            );
            let (yv, uvv) = (
                yp.create_view(&Default::default()),
                uvp.create_view(&Default::default()),
            );
            for (full_range, [y, cb, cr], rgb) in P010_VECTORS {
                ex.set_source_color(YuvColor {
                    matrix: YuvMatrix::Bt2020Ncl,
                    full_range,
                    ..Default::default()
                });
                write_video_plane(&gpu, &yp, bytemuck::cast_slice(&[y << 6; 2048]), 128);
                write_video_plane(
                    &gpu,
                    &uvp,
                    bytemuck::cast_slice(&[cb << 6, cr << 6].repeat(512)),
                    128,
                );
                let c = ex.render_imported_views(&[(&yv, &uvv); 2], p0).unwrap();
                assert!(close(&readback(&ex, c), rgb));
            }
        }
        if let Some(lim) = gpu_with_test_limits(wgpu::Limits {
            max_texture_dimension_2d: 128,
            ..wgpu::Limits::downlevel_defaults()
        }) {
            for fmt in [InputFormat::Nv12, InputFormat::Yuv420p, InputFormat::Rgba] {
                let cfg = |s| GpuExecutorConfig {
                    viewport_size: vp(64, 32),
                    ..GpuExecutorConfig::new(calib(64, 32), s, fmt)
                };
                assert!(
                    matches!(GpuExecutor::new(lim.clone(), cfg(vec![(130, 32), (64, 32)])), Err(e) if e.to_string().contains("device texture dimension limit"))
                );
                assert!(GpuExecutor::new(lim.clone(), cfg(vec![(128, 32), (64, 128)])).is_ok());
            }
        }
    }

    #[test]
    fn lens_preview_landmarks_extended_pipeline_and_downscale() {
        let Some(gpu) = gpu_or_skip() else { return };
        let mono = |src: (u32, u32)| {
            let cal = Calibration::new(
                vec![Lens::flat(src.0, src.1)],
                crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
                Framing::default(),
            );
            mk_exec(&gpu, cal, src, vec![src], InputFormat::Yuv420p)
        };
        let (w, h) = (256u32, 144u32);
        let mut ex = mono((w, h));
        let mut lens = Lens::fisheye(
            1024,
            576,
            580.0,
            550.0,
            490.0,
            300.0,
            [0.2, -0.06, 0.015, -0.001],
        );
        let mut folded = Lens::fisheye(
            3840,
            2880,
            1500.0,
            1500.0,
            1920.0,
            1440.0,
            [0.5, 0.0, -0.08, 0.0],
        );
        for (l, corrs, pts) in [
            (
                &mut lens,
                &[0.0, 0.35, 1.0][..],
                [(48, 32), (130, 80), (208, 114)],
            ),
            (&mut folded, &[1.0][..], [(16, 12), (130, 80), (240, 132)]),
        ] {
            for &corr in corrs {
                l.correction = corr;
                for (sx, sy) in pts {
                    let (u, v) = crate::lens::inverse_fisheye(
                        (f64::from(sx) + 0.5) / f64::from(w),
                        (f64::from(sy) + 0.5) / f64::from(h),
                        l,
                    )
                    .unwrap();
                    let (_, wt, act) = landmark_center(&mut ex, (w, h), (w, h), l, (sx, sy), 3);
                    assert!(
                        wt > 100.0
                            && ((u + 0.5) * 0.5 * f64::from(w) - 0.5 - act[0]).abs() < 0.75
                            && ((v + 0.5) * 0.5 * f64::from(h) - 0.5 - act[1]).abs() < 0.75
                    );
                }
            }
        }
        let down = Lens::fisheye(w, h, 145.0, 140.0, 122.0, 75.0, [0.2, -0.06, 0.015, -0.001]);
        let f = ex
            .prepare_preview_frame(
                FrameSet::Yuv420p(vec![yuv_plane((w, h), vec![16; (w * h) as usize])]),
                Default::default(),
                &[0; 2],
            )
            .unwrap();
        assert!(
            ex.render_lens_preview(&f, 1, (128, 72), &down, wgpu::TextureFormat::Rgba8Unorm)
                .is_err()
        );
        assert!(
            ex.render_lens_preview(&f, 0, (0, 72), &down, wgpu::TextureFormat::Rgba8Unorm)
                .is_err()
        );
        drop(f);
        let (u, v) =
            crate::lens::inverse_fisheye(64.5 / f64::from(w), 36.5 / f64::from(h), &down).unwrap();
        let (rgba, wt, act) = landmark_center(&mut ex, (w, h), (128, 72), &down, (64, 36), 4);
        assert!(
            wt > 50.0
                && ((u + 0.5) * 0.5 * 128.0 - 0.5 - act[0]).abs() < 0.75
                && ((v + 0.5) * 0.5 * 72.0 - 0.5 - act[1]).abs() < 0.75
                && rgba[(36 * 128 + 64) * 4] < 40
        );

        let mut small = mono((8, 8));
        let img = yuv_plane((8, 8), vec![160; 64]);
        for color in [
            YuvColor::default(),
            YuvColor::delivery(YuvMatrix::Bt2020Ncl),
        ] {
            let f = small
                .prepare_preview_frame(FrameSet::Yuv420p(vec![img.clone()]), color, &[0; 2])
                .unwrap();
            small
                .render_lens_preview(
                    &f,
                    0,
                    (8, 8),
                    &Lens::flat(8, 8),
                    wgpu::TextureFormat::Rgba8Unorm,
                )
                .unwrap();
            let ext = small
                .lens_preview
                .as_ref()
                .and_then(|s| s.pipelines.as_ref())
                .is_some_and(|p| p.1[1].is_some());
            assert_eq!(
                ext,
                crate::render::color::yuv_flags(color, OutputColorMode::Passthrough, false) != 0
            );
        }
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    #[test]
    fn host_p010_ramp_precision_and_cpu_gpu_hdr_tonemap_parity() {
        use crate::render::color::{ColorPrimaries, ColorTransfer, ToneMapOperator};
        use crate::stitch::CpuExecutor;

        let Some(gpu) = gpu_or_skip() else { return };
        if !gpu
            .device()
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            return;
        }

        // 1. Host P010 upload into Rgb10a2Unorm -> P010 delivery preserves 10-bit precision
        //    for both 10-bit BT.709 SDR and 10-bit BT.2020 HLG without 8-bit truncation.
        //    Span all 877 limited-range 10-bit luma codes (64..=940) across 1024 pixels so
        //    spec-compliant FLOAT->UNORM10 ROP rounding (D3D12 allows +-0.6 ULP, e.g. AMD
        //    DX12 rounding down by 0.5 ULP in [0.5, 0.75)) still yields >=700 distinct codes
        //    (vs <=256 under 8-bit truncation) while every pixel stays within 1 10-bit LSB.
        let (w, h) = (1024u32, 16u32);
        let cal_mono = Calibration::new(
            vec![Lens::flat(w, h)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        let in_codes: Vec<u16> = (0..w).map(|x| 64 + ((x * 876) / (w - 1)) as u16).collect();
        let ramp_y: Vec<u16> = (0..h)
            .flat_map(|_| in_codes.iter().map(|&code| code << 6))
            .collect();
        let neutral_uv = vec![512u16 << 6; (w * h / 2) as usize];
        let ramp_frame = FrameSet::P010(vec![Arc::new(P010Data {
            size: (w, h),
            y: ramp_y,
            uv: neutral_uv,
        })]);

        for color in [
            YuvColor {
                matrix: YuvMatrix::Bt709,
                samples: YuvSampleFormat::P010,
                ..Default::default()
            },
            YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                samples: YuvSampleFormat::P010,
                transfer: ColorTransfer::Hlg,
                primaries: ColorPrimaries::Bt2020,
                ..Default::default()
            },
        ] {
            let mut cfg = GpuExecutorConfig::new(cal_mono.clone(), vec![(w, h)], InputFormat::P010);
            cfg.viewport_size = vp(w, h);
            cfg.output_format = wgpu::TextureFormat::Rgb10a2Unorm;
            let mut ex = GpuExecutor::new(gpu.clone(), cfg).unwrap();
            ex.set_output_chart_override(Some(SphericalMap::Cylinder(
                crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            )))
            .unwrap();
            ex.set_source_color(color);
            let cmd = ex
                .render_frame_set(&ramp_frame, RenderPose::default())
                .unwrap();
            let _ = ex.convert_delivery(cmd, Some(0)).unwrap();
            let mut out_bytes = None;
            while let Some(frame) = ex.flush_delivery().unwrap() {
                out_bytes = Some(frame.data.to_vec());
            }
            let p010 = out_bytes.expect("flushed P010 frame");
            let mid_row = (h as usize / 2) * (w as usize) * 2;
            let row_slice = &p010[mid_row..mid_row + (w as usize) * 2];
            let mut distinct = std::collections::BTreeSet::new();
            let mut prev_code = 0u16;
            let mut max_err = 0u16;
            for (x, (px, &expected)) in row_slice.chunks_exact(2).zip(&in_codes).enumerate() {
                let code = u16::from_le_bytes([px[0], px[1]]) >> 6;
                assert!(
                    code >= prev_code,
                    "non-monotonic 10-bit luma ramp at x={x} for {color:?}: {code} < {prev_code}"
                );
                prev_code = code;
                max_err = max_err.max(code.abs_diff(expected));
                distinct.insert(code);
            }
            assert!(
                max_err <= 1,
                "expected <=1 10-bit LSB error for {color:?}, got {max_err}"
            );
            assert!(
                distinct.len() >= 700,
                "expected >=700 distinct 10-bit luma codes for {color:?}, got {}",
                distinct.len()
            );
        }

        // 2. CPU vs GPU parity for single-pass HDR-to-SDR tone-mapping (PQ + HLG x Bt2390 + Reinhard)
        //    across host P010 stereo CameraRig: exact <= 1 LSB on uniform patches (zero step-edge UV noise).
        let (pw, ph) = (64u32, 32u32);
        let stereo_cal = Calibration::new(
            vec![Lens::flat(pw, ph); 2],
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        let patches: [[u16; 3]; 14] = [
            [64, 512, 512],  // black
            [300, 512, 512], // shadow
            [502, 512, 512], // midtone
            [720, 512, 512], // HLG 75% white
            [940, 512, 512], // peak white
            [385, 221, 920], // saturated red
            [680, 180, 220], // saturated green
            [240, 910, 480], // saturated blue
            [271, 657, 533], // near-boundary in-gamut blue
            [280, 666, 541], // saturated blue gamut edge
            [698, 228, 257], // bright out-of-gamut green-cyan edge
            [564, 533, 452], // near-zero residual in-gamut cyan
            [611, 485, 426], // bright out-of-gamut green edge
            [674, 612, 396], // high-luma HLG cyan-blue edge
        ];
        let pose = RenderPose::default();

        for transfer in [ColorTransfer::Pq, ColorTransfer::Hlg] {
            let color = YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                samples: YuvSampleFormat::P010,
                transfer,
                primaries: ColorPrimaries::Bt2020,
                ..Default::default()
            };
            for op in [ToneMapOperator::Bt2390, ToneMapOperator::ReinhardExtended] {
                let mode = OutputColorMode::ToneMapSdr(op);
                let mut g = mk_exec(
                    &gpu,
                    stereo_cal.clone(),
                    (pw, ph),
                    vec![(pw, ph); 2],
                    InputFormat::P010,
                );
                g.set_source_color(color);
                g.set_output_color_mode(mode);

                let mut c =
                    CpuExecutor::new(stereo_cal.clone(), vp(pw, ph), vec![(pw, ph); 2], false)
                        .unwrap();
                c.set_source_color(color);
                c.set_output_color_mode(mode);

                for patch in patches {
                    let cam_img = Arc::new(P010Data {
                        size: (pw, ph),
                        y: vec![patch[0] << 6; (pw * ph) as usize],
                        uv: [patch[1] << 6, patch[2] << 6].repeat((pw * ph / 4) as usize),
                    });
                    let stereo_frames = FrameSet::P010(vec![cam_img.clone(), cam_img.clone()]);
                    let cmd = g.render_frame_set(&stereo_frames, pose).unwrap();
                    let gpu_rgba = readback(&g, cmd);
                    let cpu_rgba = c
                        .stitch_p010(&[cam_img.as_planes(), cam_img.as_planes()], pose)
                        .unwrap();

                    let max_diff = gpu_rgba
                        .iter()
                        .zip(&cpu_rgba)
                        .map(|(&a, &b)| a.abs_diff(b))
                        .max()
                        .unwrap_or(0);
                    assert!(
                        max_diff <= 1,
                        "CPU vs GPU tone-map mismatch for {transfer:?}/{op:?} patch {patch:?}: max channel diff = {max_diff}"
                    );
                }
            }
        }

        // 3. PreviewFrame with FrameSet::P010 + ToneMapSdr(Bt2390) matches direct GPU render
        //    and applies tone-mapping to lens preview too.
        let mut py = vec![0u16; (pw * ph) as usize];
        let mut puv = vec![512u16 << 6; (pw * ph / 2) as usize];
        for row in 0..ph {
            for col in 0..pw {
                let patch = patches[((col / 8) as usize).min(patches.len() - 1)];
                py[(row * pw + col) as usize] = patch[0] << 6;
                if row % 2 == 0 && col % 2 == 0 {
                    let idx = ((row / 2) * pw + col) as usize;
                    puv[idx] = patch[1] << 6;
                    puv[idx + 1] = patch[2] << 6;
                }
            }
        }
        let cam_img = Arc::new(P010Data {
            size: (pw, ph),
            y: py,
            uv: puv,
        });
        let stereo_frames = FrameSet::P010(vec![cam_img.clone(), cam_img.clone()]);
        let hlg = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            samples: YuvSampleFormat::P010,
            transfer: ColorTransfer::Hlg,
            primaries: ColorPrimaries::Bt2020,
            ..Default::default()
        };
        let mut g = mk_exec(
            &gpu,
            stereo_cal.clone(),
            (pw, ph),
            vec![(pw, ph); 2],
            InputFormat::P010,
        );
        g.set_source_color(hlg);
        g.set_output_color_mode(OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390));
        let direct_cmd = g.render_frame_set(&stereo_frames, pose).unwrap();
        let direct_rgba = readback(&g, direct_cmd);

        let preview = g
            .prepare_preview_frame(
                FrameSet::P010(vec![cam_img.clone(), cam_img.clone()]),
                hlg,
                &[0, 0],
            )
            .unwrap();
        let preview_cmd = g.draw_preview(&preview, pose, None).unwrap();
        let preview_rgba = readback(&g, preview_cmd);
        assert_eq!(preview_rgba, direct_rgba);

        let lens_tex = g
            .render_lens_preview(
                &preview,
                0,
                (pw, ph),
                &stereo_cal.lenses[0],
                wgpu::TextureFormat::Rgba8Unorm,
            )
            .unwrap();
        let lens_rgba = readback_rgba_sync(&gpu, &lens_tex, None).unwrap();
        assert!(lens_rgba.iter().any(|&v| v > 0));
    }

    #[test]
    fn color_grading_identity_bit_exact_and_cpu_gpu_parity() {
        use crate::render::color::{
            ColorGrade, ColorGradePreset, ColorPrimaries, ColorTransfer, ToneMapOperator,
        };
        use crate::stitch::CpuExecutor;

        let Some(gpu) = gpu_or_skip() else { return };
        let (pw, ph) = (64u32, 32u32);
        let pose = RenderPose::default();

        let stereo_cal = Calibration::new(
            vec![Lens::flat(pw, ph); 2],
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        let mono_cal = Calibration::new(
            vec![Lens::flat(pw, ph)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );

        // 1. Identity bit-exactness, zero-cost ungraded pipeline bypass, and dynamic Session toggling.
        for (cal, stream_sizes) in [
            (stereo_cal.clone(), vec![(pw, ph); 2]),
            (mono_cal.clone(), vec![(pw, ph)]),
        ] {
            let mut g = mk_exec(
                &gpu,
                cal.clone(),
                (pw, ph),
                stream_sizes.clone(),
                InputFormat::Nv12,
            );
            let cam_img = Arc::new(
                Nv12Data::new(
                    (pw, ph),
                    vec![126u8; (pw * ph) as usize],
                    [96u8, 168u8].repeat((pw * ph / 4) as usize),
                )
                .unwrap(),
            );
            let frames = FrameSet::Nv12(vec![cam_img; stream_sizes.len()]);

            let baseline = {
                let cmd = g.render_frame_set(&frames, pose).unwrap();
                readback(&g, cmd)
            };
            assert!(
                g.variant_pipelines.iter().all(|p| p.get().is_none()),
                "identity SDR render must stay on the ungraded baseline pipeline"
            );

            // Reject invalid parameters at API boundary.
            let mut bad = ColorGrade::IDENTITY;
            bad.exposure_ev = f32::NAN;
            assert!(g.set_color_grade(bad).is_err());
            assert_eq!(g.color_grade(), ColorGrade::IDENTITY);

            // Enable Daylight grade, verify output changes, then reset to IDENTITY and verify bit-exact match.
            let daylight = ColorGradePreset::Daylight.static_grade().unwrap();
            g.set_color_grade(daylight).unwrap();
            assert_eq!(g.color_grade(), daylight);
            let graded = {
                let cmd = g.render_frame_set(&frames, pose).unwrap();
                readback(&g, cmd)
            };
            assert_ne!(graded, baseline);

            g.set_color_grade(ColorGrade::IDENTITY).unwrap();
            let restored = {
                let cmd = g.render_frame_set(&frames, pose).unwrap();
                readback(&g, cmd)
            };
            assert_eq!(restored, baseline);
        }

        // 2. SDR 8-bit NV12 CPU vs GPU parity across all non-identity presets on CameraRig + MonoSurface.
        let sdr_patches: [[u8; 3]; 7] = [
            [16, 128, 128],  // black
            [52, 128, 128],  // shadow
            [126, 128, 128], // midtone
            [218, 128, 128], // highlight
            [92, 100, 195],  // warm red jersey
            [148, 86, 98],   // muted pitch green
            [84, 190, 114],  // cool blue
        ];
        for &preset in ColorGradePreset::all() {
            let Some(grade) = preset.static_grade().filter(|g| !g.is_identity()) else {
                continue;
            };
            for (cal, stream_sizes) in [
                (stereo_cal.clone(), vec![(pw, ph); 2]),
                (mono_cal.clone(), vec![(pw, ph)]),
            ] {
                let mut g = mk_exec(
                    &gpu,
                    cal.clone(),
                    (pw, ph),
                    stream_sizes.clone(),
                    InputFormat::Nv12,
                );
                g.set_color_grade(grade).unwrap();
                let mut c = CpuExecutor::new(cal, vp(pw, ph), stream_sizes.clone(), false).unwrap();
                c.set_color_grade(grade).unwrap();

                for patch in sdr_patches {
                    let cam_img = Arc::new(
                        Nv12Data::new(
                            (pw, ph),
                            vec![patch[0]; (pw * ph) as usize],
                            [patch[1], patch[2]].repeat((pw * ph / 4) as usize),
                        )
                        .unwrap(),
                    );
                    let frames = FrameSet::Nv12(vec![cam_img.clone(); stream_sizes.len()]);
                    let cmd = g.render_frame_set(&frames, pose).unwrap();
                    let gpu_rgba = readback(&g, cmd);
                    let planes: Vec<_> = (0..stream_sizes.len())
                        .map(|_| cam_img.as_planes())
                        .collect();
                    let cpu_rgba = c.stitch_nv12(&planes, pose).unwrap();
                    let max_diff = gpu_rgba
                        .iter()
                        .zip(&cpu_rgba)
                        .map(|(&a, &b)| a.abs_diff(b))
                        .max()
                        .unwrap_or(0);
                    assert!(
                        max_diff <= 1,
                        "SDR CPU vs GPU grade mismatch for {preset:?} ({} cams) patch {patch:?}: max_diff={max_diff}",
                        stream_sizes.len()
                    );
                }
            }
        }

        // 3. 10-bit P010 HDR passthrough (PQ + HLG) and HDR->SDR tone-mapped CPU vs GPU parity.
        if !gpu
            .device()
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            return;
        }
        let p010_patches: [[u16; 3]; 6] = [
            [64, 512, 512],  // black
            [280, 512, 512], // shadow
            [502, 512, 512], // midtone
            [760, 512, 512], // HDR highlight
            [420, 320, 740], // warm red
            [620, 360, 410], // pitch green
        ];
        for transfer in [ColorTransfer::Pq, ColorTransfer::Hlg] {
            let color = YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                samples: YuvSampleFormat::P010,
                transfer,
                primaries: ColorPrimaries::Bt2020,
                ..Default::default()
            };
            for mode in [
                OutputColorMode::Passthrough,
                OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
                OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended),
            ] {
                for preset in [
                    ColorGradePreset::Daylight,
                    ColorGradePreset::Dramatic,
                    ColorGradePreset::Vivid,
                ] {
                    let grade = preset.static_grade().unwrap();
                    for (cal, stream_sizes) in [
                        (stereo_cal.clone(), vec![(pw, ph); 2]),
                        (mono_cal.clone(), vec![(pw, ph)]),
                    ] {
                        let mut g = mk_exec(
                            &gpu,
                            cal.clone(),
                            (pw, ph),
                            stream_sizes.clone(),
                            InputFormat::P010,
                        );
                        g.set_source_color(color);
                        g.set_output_color_mode(mode);
                        g.set_color_grade(grade).unwrap();

                        let mut c =
                            CpuExecutor::new(cal, vp(pw, ph), stream_sizes.clone(), false).unwrap();
                        c.set_source_color(color);
                        c.set_output_color_mode(mode);
                        c.set_color_grade(grade).unwrap();

                        for patch in p010_patches {
                            let cam_img = Arc::new(P010Data {
                                size: (pw, ph),
                                y: vec![patch[0] << 6; (pw * ph) as usize],
                                uv: [patch[1] << 6, patch[2] << 6].repeat((pw * ph / 4) as usize),
                            });
                            let frames = FrameSet::P010(vec![cam_img.clone(); stream_sizes.len()]);
                            let cmd = g.render_frame_set(&frames, pose).unwrap();
                            let gpu_rgba = readback(&g, cmd);
                            let planes: Vec<_> = (0..stream_sizes.len())
                                .map(|_| cam_img.as_planes())
                                .collect();
                            let cpu_rgba = c.stitch_p010(&planes, pose).unwrap();
                            let max_diff = gpu_rgba
                                .iter()
                                .zip(&cpu_rgba)
                                .map(|(&a, &b)| a.abs_diff(b))
                                .max()
                                .unwrap_or(0);
                            assert!(
                                max_diff <= 1,
                                "P010 CPU vs GPU grade mismatch for {transfer:?}/{mode:?}/{preset:?} ({} cams) patch {patch:?}: max_diff={max_diff}",
                                stream_sizes.len()
                            );
                        }
                    }
                }
            }
        }

        // 4. 10-bit P010 HLG passthrough with Dramatic preserves 10-bit ramp precision (>500 codes)
        //    and retains HDR highlight headroom above HLG 75% SDR white.
        let (rw, rh) = (1024u32, 16u32);
        let ramp_cal = Calibration::new(
            vec![Lens::flat(rw, rh)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        let in_codes: Vec<u16> = (0..rw)
            .map(|x| 64 + ((x * 876) / (rw - 1)) as u16)
            .collect();
        let ramp_y: Vec<u16> = (0..rh)
            .flat_map(|_| in_codes.iter().map(|&code| code << 6))
            .collect();
        let ramp_frame = FrameSet::P010(vec![Arc::new(P010Data {
            size: (rw, rh),
            y: ramp_y,
            uv: vec![512u16 << 6; (rw * rh / 2) as usize],
        })]);
        let hlg = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            samples: YuvSampleFormat::P010,
            transfer: ColorTransfer::Hlg,
            primaries: ColorPrimaries::Bt2020,
            ..Default::default()
        };
        let mut cfg = GpuExecutorConfig::new(ramp_cal, vec![(rw, rh)], InputFormat::P010);
        cfg.viewport_size = vp(rw, rh);
        cfg.output_format = wgpu::TextureFormat::Rgb10a2Unorm;
        let mut ex = GpuExecutor::new(gpu.clone(), cfg).unwrap();
        ex.set_output_chart_override(Some(SphericalMap::Cylinder(
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
        )))
        .unwrap();
        ex.set_source_color(hlg);
        ex.set_color_grade(ColorGradePreset::Dramatic.static_grade().unwrap())
            .unwrap();
        let cmd = ex.render_frame_set(&ramp_frame, pose).unwrap();
        let _ = ex.convert_delivery(cmd, Some(0)).unwrap();
        let mut out_bytes = None;
        while let Some(frame) = ex.flush_delivery().unwrap() {
            out_bytes = Some(frame.data.to_vec());
        }
        let p010 = out_bytes.expect("flushed graded P010 frame");
        let mid_row = (rh as usize / 2) * (rw as usize) * 2;
        let row_slice = &p010[mid_row..mid_row + (rw as usize) * 2];
        let mut distinct = std::collections::BTreeSet::new();
        let mut prev_code = 0u16;
        for px in row_slice.chunks_exact(2) {
            let code = u16::from_le_bytes([px[0], px[1]]) >> 6;
            assert!(code >= prev_code, "graded 10-bit HLG ramp inverted");
            prev_code = code;
            distinct.insert(code);
        }
        assert!(
            distinct.len() >= 500,
            "expected >=500 distinct 10-bit codes on graded HLG ramp, got {}",
            distinct.len()
        );
        // Peak HLG pixel stays well above 75% SDR white (code ~721) while compressed below 940.
        assert!(
            prev_code > 780 && prev_code < 940,
            "expected graded HLG peak in (780, 940), got {prev_code}"
        );
    }

    #[cfg(feature = "profiling")]
    #[test]
    fn sync_stitch_and_converterless_flush_collect_gpu_stitch_timestamps() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        if !gpu
            .device()
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return;
        }
        let cal = Calibration::new(
            vec![Lens::flat(64, 36)],
            crate::projection::Cylinder::default(),
            Framing::default(),
        );
        let mut exec = mk_exec(&gpu, cal, (64, 36), vec![(64, 36)], InputFormat::Nv12);
        let y = vec![128u8; 64 * 36];
        let uv = vec![128u8; 64 * 18];
        let planes = [Nv12Planes::packed(64, &y, &uv)];
        let _rgba = exec
            .stitch(&planes, RenderPose::default())
            .expect("sync stitch succeeds");
        {
            let guard = exec.stitch_timer.lock().unwrap();
            let timer = guard.as_ref().expect("TIMESTAMP_QUERY enabled");
            assert_eq!(
                timer.collected_count(),
                1,
                "single sync stitch() must collect its GPU timestamp immediately"
            );
            assert!(
                timer.collected_samples()[0] > 0.0,
                "non-empty sync stitch() must report positive GPU duration, got {:?}",
                timer.collected_samples()
            );
            assert_ne!(timer.collected_ticks()[0], (0, 0));
            assert!(!timer.has_in_flight());
        }

        // Preview-only submission without a delivery converter collects on converterless flush
        // even without a preliminary caller-side `device.poll(Wait)`.
        let frames = FrameSet::Nv12(vec![Arc::new(Nv12Data::new((64, 36), y, uv).unwrap())]);
        let preview = exec
            .prepare_preview_frame(frames, YuvColor::default(), &[0])
            .unwrap();
        let cmd = exec
            .draw_preview(&preview, RenderPose::default(), None)
            .unwrap();
        let _sub = gpu.queue().submit(Some(cmd));
        assert!(
            exec.flush_delivery_into(|n| vec![0u8; n])
                .unwrap()
                .is_none()
        );
        let guard = exec.stitch_timer.lock().unwrap();
        let timer = guard.as_ref().expect("TIMESTAMP_QUERY enabled");
        assert_eq!(
            timer.collected_count(),
            2,
            "converterless flush must harvest completed preview GPU timestamp"
        );
        assert!(
            timer.collected_samples()[1] > 0.0,
            "non-empty preview stitch must report positive GPU duration, got {:?}",
            timer.collected_samples()
        );
        assert_ne!(timer.collected_ticks()[1], (0, 0));
        assert_ne!(
            timer.collected_ticks()[0],
            timer.collected_ticks()[1],
            "second stitch pass must not repeat stale ticks from the first pass"
        );
        assert!(!timer.has_in_flight());
    }

    #[cfg(feature = "profiling")]
    #[test]
    fn retired_yuv_converter_timestamps_survive_resize_and_matrix_change() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let cal = Calibration::new(
            vec![Lens::flat(64, 36)],
            crate::projection::Cylinder::default(),
            Framing::default(),
        );
        let mut exec = mk_exec(&gpu, cal, (64, 36), vec![(64, 36)], InputFormat::Nv12);
        exec.retired_yuv_timestamps = Some(crate::telemetry::GpuPassTimestampCoverage {
            attempted: 3,
            collected: 2,
            skipped: 1,
        });
        let cov = |e: &GpuExecutor| {
            e.gpu_timestamp_report()
                .and_then(|r| r.yuv_convert)
                .unwrap()
        };
        let b = cov(&exec);
        assert_eq!((b.attempted, b.collected, b.skipped), (3, 2, 1));
        if !gpu
            .device()
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return;
        }
        let frames = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((64, 36), vec![128; 64 * 36], vec![128; 64 * 18]).unwrap(),
        )]);
        let run_one = |e: &mut GpuExecutor, pts: i64| {
            let cmd = e.render_frame_set(&frames, RenderPose::default()).unwrap();
            let _ = e
                .convert_delivery_into(cmd, Some(pts), |n| vec![0; n])
                .unwrap();
            while e.flush_delivery_into(|n| vec![0; n]).unwrap().is_some() {}
        };
        run_one(&mut exec, 0);
        let pre = cov(&exec);
        assert!(pre.attempted >= 4 && exec.resize(96, 54).is_some());
        let post = cov(&exec);
        assert_eq!(
            (post.attempted, post.collected),
            (pre.attempted, pre.collected)
        );
        run_one(&mut exec, 33_333);
        exec.set_delivery_matrix(YuvMatrix::Bt2020Ncl);
        assert!(cov(&exec).attempted > post.attempted);
    }

    #[test]
    fn dynamic_color_matching_reduces_seam_delta_with_cpu_gpu_and_p010_parity() {
        use crate::stitch::CpuExecutor;

        let Some(gpu) = gpu_or_skip() else { return };
        let (pw, ph) = (128u32, 64u32);
        let pose = RenderPose::default();
        let cal = Calibration::new(
            vec![Lens::flat(pw, ph); 2],
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );

        let seam_delta = |rgba: &[u8]| -> f64 {
            let mut sum = 0.0f64;
            let mut n = 0usize;
            for row in (ph / 4)..(3 * ph / 4) {
                let l = ((row * pw + (pw / 2 - 16)) * 4) as usize;
                let r = ((row * pw + (pw / 2 + 16)) * 4) as usize;
                for ch in 0..3 {
                    sum += f64::from(rgba[l + ch].abs_diff(rgba[r + ch]));
                    n += 1;
                }
            }
            sum / n as f64
        };

        let make_nv12 = |y: u8, u: u8, v: u8| {
            Arc::new(
                Nv12Data::new(
                    (pw, ph),
                    vec![y; (pw * ph) as usize],
                    [u, v].repeat((pw * ph / 4) as usize),
                )
                .unwrap(),
            )
        };

        // Camera 0 neutral midtone; camera 1 brighter (+40 luma) with warm tint mismatch.
        let cam0 = make_nv12(105, 128, 128);
        let cam1 = make_nv12(145, 112, 146);
        let frames = FrameSet::Nv12(vec![cam0.clone(), cam1.clone()]);
        let planes = [cam0.as_planes(), cam1.as_planes()];

        let mut g = mk_exec(
            &gpu,
            cal.clone(),
            (pw, ph),
            vec![(pw, ph); 2],
            InputFormat::Nv12,
        );
        let mut c = CpuExecutor::new(cal.clone(), vp(pw, ph), vec![(pw, ph); 2], false).unwrap();

        // 1. Default Off mode matches baseline bit-for-bit and allocates zero gather GPU state.
        assert_eq!(g.color_match_mode(), ColorMatchMode::Off);
        assert_eq!(c.color_match_mode(), ColorMatchMode::Off);
        let gpu_off = {
            let cmd = g.render_frame_set(&frames, pose).unwrap();
            readback(&g, cmd)
        };
        let cpu_off = c.stitch_nv12(&planes, pose).unwrap();
        assert!(
            g.color_match.lock().unwrap().gpu.is_none(),
            "Off mode must not allocate GPU gather resources"
        );
        let base_delta_gpu = seam_delta(&gpu_off);
        let base_delta_cpu = seam_delta(&cpu_off);
        assert!(
            base_delta_gpu > 25.0 && base_delta_cpu > 25.0,
            "expected large baseline seam mismatch: gpu={base_delta_gpu:.2}, cpu={base_delta_cpu:.2}"
        );

        // 2. Enable Auto dynamically: frame 0 warm-start reduces seam mismatch by >80% with <=3/255 parity.
        g.set_color_match_mode(ColorMatchMode::Auto);
        c.set_color_match_mode(ColorMatchMode::Auto);
        assert_eq!(g.color_match_mode(), ColorMatchMode::Auto);
        assert_eq!(c.color_match_mode(), ColorMatchMode::Auto);
        let gpu_auto = {
            let cmd = g.render_frame_set(&frames, pose).unwrap();
            readback(&g, cmd)
        };
        let cpu_auto = c.stitch_nv12(&planes, pose).unwrap();

        let auto_delta_gpu = seam_delta(&gpu_auto);
        let auto_delta_cpu = seam_delta(&cpu_auto);
        assert!(
            auto_delta_gpu < base_delta_gpu * 0.2,
            "GPU Auto did not reduce seam delta by >80%: before={base_delta_gpu:.2}, after={auto_delta_gpu:.2}"
        );
        assert!(
            auto_delta_cpu < base_delta_cpu * 0.2,
            "CPU Auto did not reduce seam delta by >80%: before={base_delta_cpu:.2}, after={auto_delta_cpu:.2}"
        );
        let max_diff = gpu_auto
            .iter()
            .zip(&cpu_auto)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 3,
            "GPU vs CPU color-match parity exceeded 3/255: max_diff={max_diff}"
        );

        // 3. Toggling back to Off resets to identity and matches baseline bit-for-bit.
        g.set_color_match_mode(ColorMatchMode::Off);
        c.set_color_match_mode(ColorMatchMode::Off);
        let gpu_restored = {
            let cmd = g.render_frame_set(&frames, pose).unwrap();
            readback(&g, cmd)
        };
        let cpu_restored = c.stitch_nv12(&planes, pose).unwrap();
        assert_eq!(gpu_restored, gpu_off);
        assert_eq!(cpu_restored, cpu_off);

        // 4. Periodic non-stalling GPU update tracks a mid-session lighting shift.
        g.set_color_match_mode(ColorMatchMode::Auto);
        let matched_frames =
            FrameSet::Nv12(vec![make_nv12(126, 128, 128), make_nv12(126, 128, 128)]);
        let cmd = g.render_frame_set(&matched_frames, pose).unwrap();
        let _ = readback(&g, cmd);
        // Shift lighting on frame 1..=18 so an async periodic gather launches and applies.
        let mut initial_shift_delta = 0.0;
        let mut latest_shift_delta = 0.0;
        for step in 0..18 {
            let cmd = g.render_frame_set(&frames, pose).unwrap();
            let rgba = readback(&g, cmd);
            let d = seam_delta(&rgba);
            if step == 0 {
                initial_shift_delta = d;
            }
            latest_shift_delta = d;
        }
        assert!(
            latest_shift_delta < initial_shift_delta,
            "periodic async update did not reduce seam delta: initial={initial_shift_delta:.2}, latest={latest_shift_delta:.2}"
        );

        // 5. 10-bit P010 stereo compatibility and CPU/GPU parity.
        if gpu
            .device()
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            let make_p010 = |y: u16, u: u16, v: u16| {
                Arc::new(P010Data {
                    size: (pw, ph),
                    y: vec![y << 6; (pw * ph) as usize],
                    uv: [u << 6, v << 6].repeat((pw * ph / 4) as usize),
                })
            };
            let p0 = make_p010(420, 512, 512);
            let p1 = make_p010(580, 456, 576);
            let p010_frames = FrameSet::P010(vec![p0.clone(), p1.clone()]);
            let p010_planes = [p0.as_planes(), p1.as_planes()];
            let p010_color = YuvColor {
                matrix: YuvMatrix::Bt709,
                samples: YuvSampleFormat::P010,
                ..Default::default()
            };

            let mut gp = mk_exec(
                &gpu,
                cal.clone(),
                (pw, ph),
                vec![(pw, ph); 2],
                InputFormat::P010,
            );
            gp.set_source_color(p010_color);
            let mut cp = CpuExecutor::new(cal, vp(pw, ph), vec![(pw, ph); 2], false).unwrap();
            cp.set_source_color(p010_color);

            let gp_off = {
                let cmd = gp.render_frame_set(&p010_frames, pose).unwrap();
                readback(&gp, cmd)
            };
            let p010_base_delta = seam_delta(&gp_off);
            assert!(
                p010_base_delta > 25.0,
                "p010_base_delta={p010_base_delta:.2}"
            );

            gp.set_color_match_mode(ColorMatchMode::Auto);
            cp.set_color_match_mode(ColorMatchMode::Auto);
            let gp_auto = {
                let cmd = gp.render_frame_set(&p010_frames, pose).unwrap();
                readback(&gp, cmd)
            };
            let cp_auto = cp.stitch_p010(&p010_planes, pose).unwrap();
            let p010_auto_delta = seam_delta(&gp_auto);
            assert!(
                p010_auto_delta < p010_base_delta * 0.2,
                "P010 GPU Auto did not reduce seam delta by >80%: before={p010_base_delta:.2}, after={p010_auto_delta:.2}"
            );
            let p010_max_diff = gp_auto
                .iter()
                .zip(&cp_auto)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                p010_max_diff <= 3,
                "P010 GPU vs CPU color-match parity exceeded 3/255: max_diff={p010_max_diff}"
            );
        }
    }

    #[test]
    fn adaptive_color_grading_gpu_cpu_parity_zero_overhead_and_reset() {
        use crate::stitch::CpuExecutor;
        use crate::stitch::test_support::rp;

        let Some(gpu) = gpu_or_skip() else {
            return;
        };
        let (pw, ph) = (128u32, 96u32);
        let pose = rp(0.0, 0.0, 75.0);
        let stereo_cal = calib(pw, ph);
        let mono_cal = Calibration::new(
            vec![Lens::flat(pw, ph)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );

        // Build a synthetic NV12 frame with distinct sky (top rows) and turf (bottom rows).
        let make_scene_nv12 = |sky_yuv: [u8; 3], field_yuv: [u8; 3]| -> Arc<Nv12Data> {
            let split_row = ph / 3;
            let mut y = vec![0u8; (pw * ph) as usize];
            for row in 0..ph {
                let yv = if row < split_row {
                    sky_yuv[0]
                } else {
                    field_yuv[0]
                };
                let start = (row * pw) as usize;
                y[start..start + pw as usize].fill(yv);
            }
            let mut uv = vec![128u8; (pw * ph / 2) as usize];
            for crow in 0..(ph / 2) {
                let (cu, cv) = if crow * 2 < split_row {
                    (sky_yuv[1], sky_yuv[2])
                } else {
                    (field_yuv[1], field_yuv[2])
                };
                let start = (crow * pw) as usize;
                for px in uv[start..start + pw as usize].chunks_exact_mut(2) {
                    px[0] = cu;
                    px[1] = cv;
                }
            }
            Arc::new(Nv12Data::new((pw, ph), y, uv).unwrap())
        };

        // Bright daylight sky (bright blue-white) + sunlit green pitch.
        let day_cam = make_scene_nv12([212, 142, 118], [136, 98, 108]);
        // Night floodlit: dark sky + brightly lit pitch.
        let night_cam = make_scene_nv12([22, 128, 128], [132, 108, 114]);

        for (label, cal, stream_sizes) in [
            ("stereo", stereo_cal, vec![(pw, ph); 2]),
            ("mono_cylinder", mono_cal, vec![(pw, ph)]),
        ] {
            let mut g = mk_exec(
                &gpu,
                cal.clone(),
                (pw, ph),
                stream_sizes.clone(),
                InputFormat::Nv12,
            );
            let mut c = CpuExecutor::new(cal, vp(pw, ph), stream_sizes.clone(), false).unwrap();

            let day_frames = FrameSet::Nv12(vec![day_cam.clone(); stream_sizes.len()]);
            let day_planes: Vec<_> = (0..stream_sizes.len())
                .map(|_| day_cam.as_planes())
                .collect();
            let night_frames = FrameSet::Nv12(vec![night_cam.clone(); stream_sizes.len()]);
            let night_planes: Vec<_> = (0..stream_sizes.len())
                .map(|_| night_cam.as_planes())
                .collect();

            // 1. Static/Off path has zero adaptive GPU compute allocations.
            assert_eq!(g.color_grade_mode(), ColorGradeMode::default());
            assert_eq!(c.color_grade_mode(), ColorGradeMode::default());
            let _ = {
                let cmd = g.render_frame_set(&day_frames, pose).unwrap();
                readback(&g, cmd)
            };
            assert!(
                g.adaptive_color.lock().unwrap().gpu.is_none(),
                "{label}: Static/None mode must not allocate adaptive GPU compute resources"
            );

            // 2. Auto mode warm-starts on frame 0 and matches CPU within <= 2/255 LSB.
            g.set_color_grade_mode(ColorGradeMode::Auto).unwrap();
            c.set_color_grade_mode(ColorGradeMode::Auto).unwrap();
            assert_eq!(g.color_grade_mode(), ColorGradeMode::Auto);
            assert_eq!(c.color_grade_mode(), ColorGradeMode::Auto);

            let gpu_day = {
                let cmd = g.render_frame_set(&day_frames, pose).unwrap();
                readback(&g, cmd)
            };
            let cpu_day = c.stitch_nv12(&day_planes, pose).unwrap();
            let g_day_grade = g.color_grade();
            let c_day_grade = c.color_grade();
            assert!(
                !g_day_grade.is_identity(),
                "{label}: frame-0 Auto warm-start must apply non-identity grade"
            );
            assert!(
                (g_day_grade.highlights - c_day_grade.highlights).abs() < 0.02,
                "{label}: GPU vs CPU daylight grade diverged: gpu={g_day_grade:?}, cpu={c_day_grade:?}"
            );
            let day_max_diff = gpu_day
                .iter()
                .zip(&cpu_day)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                day_max_diff <= 2,
                "{label}: GPU vs CPU adaptive daylight parity exceeded 2/255: max_diff={day_max_diff}"
            );

            // 3. reset_temporal_color() re-arms warm-start so a seek into night immediately adapts.
            g.reset_temporal_color();
            c.reset_temporal_color();
            assert_eq!(g.color_grade(), ColorGrade::IDENTITY);
            assert_eq!(c.color_grade(), ColorGrade::IDENTITY);

            let gpu_night = {
                let cmd = g.render_frame_set(&night_frames, pose).unwrap();
                readback(&g, cmd)
            };
            let cpu_night = c.stitch_nv12(&night_planes, pose).unwrap();
            let g_night_grade = g.color_grade();
            let c_night_grade = c.color_grade();
            assert!(
                g_night_grade.highlights < g_day_grade.highlights - 0.10,
                "{label}: night warm-start after reset must compress highlights more than daylight: day={g_day_grade:?}, night={g_night_grade:?}"
            );
            assert!(
                (g_night_grade.highlights - c_night_grade.highlights).abs() < 0.02,
                "{label}: GPU vs CPU night grade diverged: gpu={g_night_grade:?}, cpu={c_night_grade:?}"
            );
            let night_max_diff = gpu_night
                .iter()
                .zip(&cpu_night)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                night_max_diff <= 2,
                "{label}: GPU vs CPU adaptive night parity exceeded 2/255: max_diff={night_max_diff}"
            );

            // 4. All-black frame-0 fade-in retries immediately without waiting 15 frames.
            let black_cam = make_scene_nv12([0, 128, 128], [0, 128, 128]);
            let black_frames = FrameSet::Nv12(vec![black_cam.clone(); stream_sizes.len()]);
            let black_planes: Vec<_> = (0..stream_sizes.len())
                .map(|_| black_cam.as_planes())
                .collect();
            g.reset_temporal_color();
            c.reset_temporal_color();
            let _ = {
                let cmd = g.render_frame_set(&black_frames, pose).unwrap();
                readback(&g, cmd)
            };
            let _ = c.stitch_nv12(&black_planes, pose).unwrap();
            assert_eq!(g.color_grade(), ColorGrade::IDENTITY);
            assert_eq!(c.color_grade(), ColorGrade::IDENTITY);

            // Frame 1 (valid daylight): CPU adapts immediately; GPU dispatches async retry
            // and completes on the next draw without a 15-frame delay.
            let _ = c.stitch_nv12(&day_planes, pose).unwrap();
            assert!(
                !c.color_grade().is_identity(),
                "{label}: CPU must retry immediately after black frame 0"
            );
            let _ = {
                let cmd = g.render_frame_set(&day_frames, pose).unwrap();
                readback(&g, cmd)
            };
            let _ = g.gpu.device().poll(wgpu::PollType::wait_indefinitely());
            let _ = {
                let cmd = g.render_frame_set(&day_frames, pose).unwrap();
                readback(&g, cmd)
            };
            assert!(
                !g.color_grade().is_identity(),
                "{label}: GPU must retry asynchronously after black frame 0 without waiting 15 frames"
            );

            // 5. Redrawing the same PreviewFrame (panning while paused) must not advance cadence.
            let preview_frame = g
                .prepare_preview_frame(
                    FrameSet::Nv12(vec![night_cam.clone(); stream_sizes.len()]),
                    YuvColor::default(),
                    &vec![0; stream_sizes.len()],
                )
                .unwrap();
            let first_cmd = g.draw_preview(&preview_frame, pose, None).unwrap();
            let _ = readback(&g, first_cmd);
            let grade_after_first = g.color_grade();
            let counter_after_first = g.adaptive_color.lock().unwrap().frames_since_gather;
            for step in 1..=20 {
                let panned = RenderPose {
                    yaw: step as f32 * 0.02,
                    ..pose
                };
                let cmd = g.draw_preview(&preview_frame, panned, None).unwrap();
                let _ = readback(&g, cmd);
            }
            assert_eq!(
                g.adaptive_color.lock().unwrap().frames_since_gather,
                counter_after_first,
                "{label}: paused preview redraws must not advance gather cadence"
            );
            assert_eq!(
                g.color_grade(),
                grade_after_first,
                "{label}: paused preview redraws must not drift adaptive grade"
            );
        }
    }

    #[test]
    fn prepared_frame_and_lens_preview_use_per_frame_bt2020_grading_weights() {
        use crate::render::color::{
            ColorGrade, ColorPrimaries, ColorTransfer, ToneMapOperator, apply_output_color,
            yuv_to_rgb,
        };

        let Some(gpu) = gpu_or_skip() else {
            return;
        };
        let (pw, ph) = (64u32, 32u32);
        let pose = RenderPose::default();
        let stereo_cal = Calibration::new(
            vec![Lens::flat(pw, ph); 2],
            crate::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        );
        let mono_cal = Calibration::new(
            vec![Lens::flat(pw, ph)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );

        // Maximal temperature + tint shift makes BT.2020 vs BT.709 WB normalization
        // visibly distinct (~4 codes at bright neutral).
        let grade = ColorGrade {
            temperature: 1.0,
            tint: 1.0,
            ..ColorGrade::IDENTITY
        };
        let bt2020_sdr = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            full_range: false,
            samples: YuvSampleFormat::Unorm8,
            transfer: ColorTransfer::Sdr,
            primaries: ColorPrimaries::Bt2020,
        };
        let patch_yuv = [196u8, 128u8, 128u8];
        let patch_rgb = yuv_to_rgb(
            f64::from(patch_yuv[0]) / 255.0,
            f64::from(patch_yuv[1]) / 255.0,
            f64::from(patch_yuv[2]) / 255.0,
            bt2020_sdr,
        );

        // Sanity: BT.2020 Passthrough grading weights produce measurably different RGB than BT.709.
        let exp_pass_bt2020 =
            apply_output_color(patch_rgb, bt2020_sdr, OutputColorMode::Passthrough, grade)
                .map(|c| (c * 255.0).round() as u8);
        let wrong_pass_bt709 = apply_output_color(
            patch_rgb,
            YuvColor::default(),
            OutputColorMode::Passthrough,
            grade,
        )
        .map(|c| (c * 255.0).round() as u8);
        assert!(
            exp_pass_bt2020
                .iter()
                .zip(wrong_pass_bt709)
                .any(|(&a, b)| a.abs_diff(b) >= 2),
            "test patch must separate BT.2020 ({exp_pass_bt2020:?}) from BT.709 ({wrong_pass_bt709:?}) grading weights"
        );

        let center_px = |rgba: &[u8]| -> [u8; 3] {
            let idx = (((ph / 2) * pw + (pw / 2)) * 4) as usize;
            assert_eq!(rgba[idx + 3], 255, "center pixel must be opaque");
            [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
        };

        let cam_img = Arc::new(
            Nv12Data::new(
                (pw, ph),
                vec![patch_yuv[0]; (pw * ph) as usize],
                [patch_yuv[1], patch_yuv[2]].repeat((pw * ph / 4) as usize),
            )
            .unwrap(),
        );

        for mode in [
            OutputColorMode::Passthrough,
            OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
        ] {
            let expected = apply_output_color(patch_rgb, bt2020_sdr, mode, grade)
                .map(|c| (c * 255.0).round() as u8);

            for (label, cal, stream_sizes) in [
                ("stereo", stereo_cal.clone(), vec![(pw, ph); 2]),
                ("mono", mono_cal.clone(), vec![(pw, ph)]),
            ] {
                // Keep executor.color = BT.709 default while prepared preview carries BT.2020!
                let mut g = mk_exec(
                    &gpu,
                    cal.clone(),
                    (pw, ph),
                    stream_sizes.clone(),
                    InputFormat::Nv12,
                );
                assert_eq!(g.color, YuvColor::default());
                g.set_output_color_mode(mode);
                g.set_color_grade(grade).unwrap();

                let preview = g
                    .prepare_preview_frame(
                        FrameSet::Nv12(vec![cam_img.clone(); stream_sizes.len()]),
                        bt2020_sdr,
                        &vec![0; stream_sizes.len()],
                    )
                    .unwrap();
                let preview_cmd = g.draw_preview(&preview, pose, None).unwrap();
                let preview_rgba = readback(&g, preview_cmd);
                let got_preview = center_px(&preview_rgba);
                let preview_diff = got_preview
                    .iter()
                    .zip(expected)
                    .map(|(&a, b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                assert!(
                    preview_diff <= 1,
                    "draw_preview {label}/{mode:?} BT.2020 parity failed: got={got_preview:?}, expected={expected:?}"
                );

                let lens_tex = g
                    .render_lens_preview(
                        &preview,
                        0,
                        (pw, ph),
                        &cal.lenses[0],
                        wgpu::TextureFormat::Rgba8Unorm,
                    )
                    .unwrap();
                let lens_rgba = readback_rgba_sync(&gpu, &lens_tex, None).unwrap();
                let got_lens = center_px(&lens_rgba);
                let lens_diff = got_lens
                    .iter()
                    .zip(expected)
                    .map(|(&a, b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                assert!(
                    lens_diff <= 1,
                    "render_lens_preview {label}/{mode:?} BT.2020 parity failed: got={got_lens:?}, expected={expected:?}"
                );
            }
        }

        // Also cover P010 PQ BT.2020 prepared frame + lens preview on an executor with BT.709 default.
        if gpu
            .device()
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        {
            let bt2020_pq = YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                full_range: false,
                samples: YuvSampleFormat::P010,
                transfer: ColorTransfer::Pq,
                primaries: ColorPrimaries::Bt2020,
            };
            let pq_code = [540u16, 512u16, 512u16];
            let unorm = |c: u16| f64::from(c << 6) / 65535.0;
            let pq_rgb = yuv_to_rgb(
                unorm(pq_code[0]),
                unorm(pq_code[1]),
                unorm(pq_code[2]),
                bt2020_pq,
            );
            let pq_img = Arc::new(P010Data {
                size: (pw, ph),
                y: vec![pq_code[0] << 6; (pw * ph) as usize],
                uv: [pq_code[1] << 6, pq_code[2] << 6].repeat((pw * ph / 4) as usize),
            });

            for mode in [
                OutputColorMode::Passthrough,
                OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390),
            ] {
                let expected = apply_output_color(pq_rgb, bt2020_pq, mode, grade)
                    .map(|c| (c * 255.0).round() as u8);
                let mut g = mk_exec(
                    &gpu,
                    stereo_cal.clone(),
                    (pw, ph),
                    vec![(pw, ph); 2],
                    InputFormat::Nv12,
                );
                assert_eq!(g.color, YuvColor::default());
                g.set_output_color_mode(mode);
                g.set_color_grade(grade).unwrap();

                let preview = g
                    .prepare_preview_frame(
                        FrameSet::P010(vec![pq_img.clone(), pq_img.clone()]),
                        bt2020_pq,
                        &[0, 0],
                    )
                    .unwrap();
                let preview_cmd = g.draw_preview(&preview, pose, None).unwrap();
                let preview_rgba = readback(&g, preview_cmd);
                let got_preview = center_px(&preview_rgba);
                assert!(
                    got_preview
                        .iter()
                        .zip(expected)
                        .all(|(&a, b)| a.abs_diff(b) <= 1),
                    "P010 draw_preview {mode:?} parity failed: got={got_preview:?}, expected={expected:?}"
                );

                let lens_tex = g
                    .render_lens_preview(
                        &preview,
                        0,
                        (pw, ph),
                        &stereo_cal.lenses[0],
                        wgpu::TextureFormat::Rgba8Unorm,
                    )
                    .unwrap();
                let lens_rgba = readback_rgba_sync(&gpu, &lens_tex, None).unwrap();
                let got_lens = center_px(&lens_rgba);
                assert!(
                    got_lens
                        .iter()
                        .zip(expected)
                        .all(|(&a, b)| a.abs_diff(b) <= 1),
                    "P010 render_lens_preview {mode:?} parity failed: got={got_lens:?}, expected={expected:?}"
                );
            }
        }
    }

    #[test]
    fn gpu_strided_external_nv12_matches_packed_and_releases_backing_with_live_weak() {
        use crate::source::Nv12PlaneBuffer;
        use std::sync::atomic::{AtomicBool, Ordering};

        let Some(gpu) = gpu_or_skip() else { return };

        struct ExternalGpuNv12 {
            size: (u32, u32),
            y: Vec<u8>,
            uv: Vec<u8>,
            y_stride: usize,
            uv_stride: usize,
            dropped: Arc<AtomicBool>,
        }

        impl Drop for ExternalGpuNv12 {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::Release);
            }
        }

        impl Nv12PlaneBuffer for ExternalGpuNv12 {
            fn size(&self) -> (u32, u32) {
                self.size
            }
            fn y_plane(&self) -> &[u8] {
                &self.y
            }
            fn uv_plane(&self) -> &[u8] {
                &self.uv
            }
            fn y_stride(&self) -> usize {
                self.y_stride
            }
            fn uv_stride(&self) -> usize {
                self.uv_stride
            }
        }

        let pad_plane =
            |src: &[u8], row_bytes: usize, rows: usize, stride: usize, exact_min: bool| {
                let len = if exact_min {
                    (rows - 1) * stride + row_bytes
                } else {
                    rows * stride
                };
                let mut dst = vec![0xEE; len];
                for r in 0..rows {
                    dst[r * stride..r * stride + row_bytes]
                        .copy_from_slice(&src[r * row_bytes..(r + 1) * row_bytes]);
                }
                dst
            };

        let (cw, ch) = (64u32, 32u32);
        let y0: Vec<u8> = (0..(cw * ch) as usize)
            .map(|i| 24 + ((i * 11) % 200) as u8)
            .collect();
        let uv0: Vec<u8> = (0..(cw * ch / 2) as usize)
            .map(|i| 48 + ((i * 7) % 160) as u8)
            .collect();
        let y1: Vec<u8> = (0..(cw * ch) as usize)
            .map(|i| 32 + ((i * 13) % 190) as u8)
            .collect();
        let uv1: Vec<u8> = (0..(cw * ch / 2) as usize)
            .map(|i| 200 - ((i * 5) % 150) as u8)
            .collect();

        let packed_cams = [
            Arc::new(Nv12Data::new((cw, ch), y0.clone(), uv0.clone()).unwrap()),
            Arc::new(Nv12Data::new((cw, ch), y1.clone(), uv1.clone()).unwrap()),
        ];
        let packed_frames = FrameSet::Nv12(packed_cams.to_vec());
        let mut ex = flat_stereo(&gpu, InputFormat::Nv12);
        let pose = RenderPose::default();
        let ref_rgba = {
            let c = ex.render_frame_set(&packed_frames, pose).unwrap();
            readback(&ex, c)
        };
        let ref_preview = {
            let p = ex
                .prepare_preview_frame(
                    FrameSet::Nv12(packed_cams.to_vec()),
                    YuvColor::default(),
                    &[0, 0],
                )
                .unwrap();
            let c = ex.draw_preview(&p, pose, None).unwrap();
            readback(&ex, c)
        };

        for (y_stride, uv_stride, exact_min) in [
            (256usize, 256usize, false),
            (cw as usize + 19, cw as usize + 37, true),
        ] {
            let d0 = Arc::new(AtomicBool::new(false));
            let d1 = Arc::new(AtomicBool::new(false));
            let c0 = Arc::new(
                Nv12Data::from_external(ExternalGpuNv12 {
                    size: (cw, ch),
                    y: pad_plane(&y0, cw as usize, ch as usize, y_stride, exact_min),
                    uv: pad_plane(&uv0, cw as usize, (ch / 2) as usize, uv_stride, exact_min),
                    y_stride,
                    uv_stride,
                    dropped: Arc::clone(&d0),
                })
                .unwrap(),
            );
            let c1 = Arc::new(
                Nv12Data::from_external(ExternalGpuNv12 {
                    size: (cw, ch),
                    y: pad_plane(&y1, cw as usize, ch as usize, y_stride, exact_min),
                    uv: pad_plane(&uv1, cw as usize, (ch / 2) as usize, uv_stride, exact_min),
                    y_stride,
                    uv_stride,
                    dropped: Arc::clone(&d1),
                })
                .unwrap(),
            );

            // Direct stitch(&[Nv12Planes]) with strided planes.
            let direct_rgba = ex.stitch(&[c0.as_planes(), c1.as_planes()], pose).unwrap();
            assert_eq!(direct_rgba, ref_rgba);

            // FrameSet::Nv12 upload + upload reuse + immediate external drop while Weak stays in StreamUpload.
            let ext_frames = FrameSet::Nv12(vec![Arc::clone(&c0), Arc::clone(&c1)]);
            let frame_rgba = {
                let c = ex.render_frame_set(&ext_frames, pose).unwrap();
                readback(&ex, c)
            };
            assert_eq!(frame_rgba, ref_rgba);
            assert_eq!(ex.upload_frame_set(&ext_frames).unwrap(), 0);

            // Preview upload path with strided NV12.
            let prev_rgba = {
                let p = ex
                    .prepare_preview_frame(
                        FrameSet::Nv12(vec![c0, c1]),
                        YuvColor::default(),
                        &[0, 0],
                    )
                    .unwrap();
                let c = ex.draw_preview(&p, pose, None).unwrap();
                readback(&ex, c)
            };
            assert_eq!(prev_rgba, ref_preview);

            assert!(!d0.load(Ordering::Acquire) && !d1.load(Ordering::Acquire));
            drop(ext_frames);
            assert!(
                d0.load(Ordering::Acquire) && d1.load(Ordering::Acquire),
                "external Nv12PlaneBuffer must drop immediately even while StreamUpload retains Weak"
            );
            assert!(ex.streams.iter().all(|s| matches!(
                &s.uploaded,
                Some(UploadedImage::Nv12(w)) if w.upgrade().is_none()
            )));
        }
    }
}
