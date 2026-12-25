//! CPU software stitching backend: validated calibration, exact `f64` reference oracle,
//! and fast dynamic-viewport 4:2:0 tile delivery.

mod fast_color;
mod fast_render;
mod pool;
mod tile_plan;

use std::sync::Mutex;

use crate::calibration::{Calibration, Framing, Lens, Projection};
use crate::geometry::RenderPose;
use crate::projection::SphericalMap;
use crate::render::adaptive_color::{
    AdaptiveColorController, DEFAULT_UPDATE_INTERVAL as ADAPTIVE_UPDATE_INTERVAL, SceneSampleTable,
};
use crate::render::color::{
    ColorGrade, ColorGradeMode, OutputColorMode, PreparedColorGrade, YuvColor, YuvSampleFormat,
    YuvToRgb, apply_output_color_prepared, nonlinear_rgb_to_scene_linear,
};
use crate::render::color_match::{
    CameraColorTransform, ColorMatchMode, ColorMatchSolver, DEFAULT_UPDATE_INTERVAL, OverlapTable,
    VALID_Y_MAX, VALID_Y_MIN, apply_color_transfer_f64, rgb_to_yuv_f64,
};
use crate::render::planes::{Nv12Planes, P010Planes, Yuv420pPlanes};
use crate::render::viewport::ViewportSize;
use crate::render::{displayed_stream_size, validate_camera_rotations};
use crate::sink::{HostOutputPlanesMut, PixelFormat};
use crate::source::{FrameSet, StreamLayout};

use self::fast_color::{ColorMatchRgb, PreparedOutputColor};
use self::fast_render::{FastSourcePlanes, render_frame_delivery};
use self::pool::CpuWorkerPool;
use self::tile_plan::{CachedFramePlan, FastRig, FrameGeometry, GeometryKey, TILE_SIZE};
use super::StitchError;

/// Squared minification range in source texels per output pixel (`1.35^2..2.0^2`).
/// SYNC_WITH: `shaders/video_sampling.wgsl` `RGSS_MIN_SQ` / `RGSS_FULL_SQ`.
const RGSS_MIN_SQ: f64 = 1.8225;
const RGSS_FULL_SQ: f64 = 4.0;

/// Canonical 4-tap rotated-grid supersampling sub-pixel offsets.
/// SYNC_WITH: `shaders/video_sampling.wgsl` `sample_video_aa`.
const RGSS_OFFSETS: [(f64, f64); 4] = [
    (-0.375, -0.125),
    (0.125, -0.375),
    (-0.125, 0.375),
    (0.375, 0.125),
];

pub(crate) struct CpuColorMatchState {
    mode: ColorMatchMode,
    update_interval: u32,
    frames_since_gather: u32,
    warm_started: bool,
    cached_key: Option<(Vec<crate::projection::RigCamera>, Vec<Lens>, Framing)>,
    table: OverlapTable,
    solver: ColorMatchSolver,
}

impl CpuColorMatchState {
    fn new(cam_count: usize) -> Self {
        Self {
            mode: ColorMatchMode::Off,
            update_interval: DEFAULT_UPDATE_INTERVAL,
            frames_since_gather: 0,
            warm_started: false,
            cached_key: None,
            table: OverlapTable::empty(cam_count),
            solver: ColorMatchSolver::new(cam_count),
        }
    }

    fn reset(&mut self) {
        self.warm_started = false;
        self.frames_since_gather = 0;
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

    fn prepare_transforms(
        &mut self,
        rig: &crate::projection::CameraRig,
        calib: &Calibration,
        layout: &StreamLayout,
        disp_sizes: &[(u32, u32)],
        samplers: &[impl Fn(f64, f64) -> [f64; 3]],
    ) -> Vec<CameraColorTransform> {
        let cam_count = rig.cameras.len();
        if self.mode == ColorMatchMode::Off || cam_count < 2 {
            return vec![CameraColorTransform::IDENTITY; cam_count];
        }
        let key_hit = self.cached_key.as_ref().is_some_and(|(cams, lenses, fr)| {
            *cams == rig.cameras && *lenses == calib.lenses && *fr == calib.framing
        });
        if !key_hit {
            self.table = OverlapTable::from_calibration(calib);
            self.cached_key = Some((rig.cameras.clone(), calib.lenses.clone(), calib.framing));
            self.solver = ColorMatchSolver::new(self.table.cam_count());
            self.reset();
        }
        if self.table.is_empty() {
            return vec![CameraColorTransform::IDENTITY; cam_count];
        }
        let due = !self.warm_started || self.frames_since_gather >= self.update_interval;
        if due {
            let mut samples = vec![[0.0f32; 4]; self.table.total_slots()];
            for (c, &(base, count)) in self.table.camera_ranges().iter().enumerate() {
                if count == 0 || c >= layout.cameras.len() {
                    continue;
                }
                let binding = layout.cameras[c];
                let disp = disp_sizes[binding.stream];
                let sampler = &samplers[binding.stream];
                for local_idx in 0..count {
                    let slot = base + local_idx;
                    let local_uv = self.table.sample_uvs()[slot];
                    let mapped =
                        binding.map_uv(f64::from(local_uv[0]), f64::from(local_uv[1]), disp);
                    let rgb = sampler(mapped[0], mapped[1]);
                    let yuv = rgb_to_yuv_f64(rgb);
                    let y = yuv[0] as f32;
                    let valid = if (VALID_Y_MIN..=VALID_Y_MAX).contains(&y) {
                        1.0
                    } else {
                        0.0
                    };
                    samples[slot] = [y, yuv[1] as f32, yuv[2] as f32, valid];
                }
            }
            self.solver.update_from_samples(&self.table, &samples);
            self.warm_started = true;
            self.frames_since_gather = 0;
        } else {
            self.frames_since_gather = self.frames_since_gather.saturating_add(1);
        }
        self.solver.transforms().to_vec()
    }
}

pub(crate) struct CpuAdaptiveColorState {
    update_interval: u32,
    frames_since_gather: u32,
    cached_key: Option<(Projection, Vec<Lens>, Framing)>,
    table: SceneSampleTable,
    controller: AdaptiveColorController,
}

impl CpuAdaptiveColorState {
    fn new(cam_count: usize) -> Self {
        Self {
            update_interval: ADAPTIVE_UPDATE_INTERVAL,
            frames_since_gather: 0,
            cached_key: None,
            table: SceneSampleTable::empty(cam_count),
            controller: AdaptiveColorController::new(),
        }
    }

    fn reset(&mut self) {
        self.frames_since_gather = 0;
        self.controller.reset();
    }

    fn invalidate_calibration(&mut self) {
        self.cached_key = None;
        self.reset();
    }

    fn prepare_grade(
        &mut self,
        calib: &Calibration,
        layout: &StreamLayout,
        disp_sizes: &[(u32, u32)],
        samplers: &[impl Fn(f64, f64) -> [f64; 3]],
        color: YuvColor,
    ) -> ColorGrade {
        let key_hit = self.cached_key.as_ref().is_some_and(|(proj, lenses, fr)| {
            *proj == calib.projection && *lenses == calib.lenses && *fr == calib.framing
        });
        if !key_hit {
            self.table = SceneSampleTable::from_calibration(calib);
            self.cached_key = Some((
                calib.projection.clone(),
                calib.lenses.clone(),
                calib.framing,
            ));
            self.reset();
        }
        if self.table.is_empty() {
            return ColorGrade::IDENTITY;
        }
        let due =
            !self.controller.has_estimate() || self.frames_since_gather >= self.update_interval;
        if due {
            let mut samples = vec![[0.0f32; 4]; self.table.total_slots()];
            for (c, &(base, count)) in self.table.camera_ranges().iter().enumerate() {
                if count == 0 || c >= layout.cameras.len() {
                    continue;
                }
                let binding = layout.cameras[c];
                let disp = disp_sizes[binding.stream];
                let sampler = &samplers[binding.stream];
                for local_idx in 0..count {
                    let slot = base + local_idx;
                    let local_uv = self.table.sample_uvs()[slot];
                    let mapped =
                        binding.map_uv(f64::from(local_uv[0]), f64::from(local_uv[1]), disp);
                    let rgb = sampler(mapped[0], mapped[1]);
                    let (lin, max_nl) = nonlinear_rgb_to_scene_linear(rgb, color);
                    samples[slot] = [lin[0], lin[1], lin[2], max_nl];
                }
            }
            self.controller.update_from_samples(&self.table, &samples);
            self.frames_since_gather = 0;
        } else {
            self.frames_since_gather = self.frames_since_gather.saturating_add(1);
        }
        self.controller.grade()
    }
}

/// CPU delivery rendering quality preset.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CpuRenderQuality {
    /// Default reference-grade rendering: 4-tap RGSS under minification,
    /// full-res cosited `[1,2,1]/4 × [1,1]/2` chroma, and per-quad gamut fallback.
    #[default]
    Reference,
    /// Real-time low-power CPU rendering: 1-tap bilinear luma (SIMD NEON/AVX2)
    /// and direct half-resolution bilinear chroma (1 UV sample per 2×2 block),
    /// skipping 4-tap RGSS, cosited chroma halos, and per-quad RGB gamut fallbacks.
    FastRealtime,
}

/// CPU software backend: pure Rust, wgpu-free.
pub struct CpuExecutor {
    pub(crate) calib: Calibration,
    pub(crate) viewport_size: ViewportSize,
    pub(crate) stream_layout: StreamLayout,
    pub(crate) color: YuvColor,
    pub(crate) output_color_mode: OutputColorMode,
    color_grade_mode: ColorGradeMode,
    adaptive_color: Mutex<CpuAdaptiveColorState>,
    pub(crate) output_chart_override: Option<SphericalMap>,
    pub(crate) orientations: Vec<u32>,
    color_match_mode: ColorMatchMode,
    color_match: Mutex<CpuColorMatchState>,
    calib_gen: u64,
    fast_rig: Option<FastRig>,
    prepared_output_color: Option<((YuvColor, OutputColorMode, ColorGrade), PreparedOutputColor)>,
    render_quality: CpuRenderQuality,
    worker_threads: Option<usize>,
    worker_pool: Option<CpuWorkerPool>,
    last_geom_key: Option<GeometryKey>,
    cached_plan: Option<CachedFramePlan>,
}

fn build_fast_rig(calib: &Calibration) -> Option<FastRig> {
    match &calib.projection {
        Projection::CameraRig(rig) => Some(FastRig::from_rig(rig, &calib.lenses, &calib.framing)),
        _ => None,
    }
}

impl CpuExecutor {
    /// Configure a CPU executor for a fixed stream layout and output viewport.
    pub fn new(
        calib: Calibration,
        viewport_size: ViewportSize,
        stream_layout: impl Into<StreamLayout>,
        full_range: bool,
    ) -> Result<Self, StitchError> {
        let stream_layout = stream_layout.into();
        calib
            .validate()
            .map_err(|e| StitchError::InvalidConfig(e.to_string()))?;
        viewport_size
            .validate()
            .map_err(StitchError::InvalidConfig)?;
        stream_layout
            .validate(calib.projection.camera_count(), true)
            .map_err(StitchError::InvalidConfig)?;
        let orientations = vec![0; stream_layout.stream_sizes.len()];
        let cam_count = calib.projection.camera_count();
        let fast_rig = build_fast_rig(&calib);
        Ok(Self {
            calib,
            viewport_size,
            stream_layout,
            color: YuvColor {
                full_range,
                ..Default::default()
            },
            output_color_mode: OutputColorMode::Passthrough,
            color_grade_mode: ColorGradeMode::default(),
            adaptive_color: Mutex::new(CpuAdaptiveColorState::new(cam_count)),
            output_chart_override: None,
            orientations,
            color_match_mode: ColorMatchMode::Off,
            color_match: Mutex::new(CpuColorMatchState::new(cam_count)),
            calib_gen: 1,
            fast_rig,
            prepared_output_color: None,
            render_quality: CpuRenderQuality::Reference,
            worker_threads: None,
            worker_pool: None,
            last_geom_key: None,
            cached_plan: None,
        })
    }

    /// Active CPU delivery rendering quality preset.
    pub fn render_quality(&self) -> CpuRenderQuality {
        self.render_quality
    }

    /// Configure the CPU delivery rendering quality preset.
    ///
    /// Invalidates any cached static-pose tile plan when the preset changes so RGSS and
    /// tile-subdivision decisions are rebuilt for the new quality mode.
    pub fn set_render_quality(&mut self, quality: CpuRenderQuality) {
        if self.render_quality != quality {
            self.render_quality = quality;
            self.last_geom_key = None;
            self.cached_plan = None;
        }
    }

    /// Configured total worker count for CPU delivery (`None` = automatic parallelism).
    pub fn worker_threads(&self) -> Option<usize> {
        self.worker_threads
    }

    /// Configure the total worker count for CPU delivery (including the calling thread).
    ///
    /// - `None`: automatic (`std::thread::available_parallelism()`).
    /// - `Some(1)`: inline single-threaded execution with zero spawned worker threads.
    /// - `Some(n)` (`n >= 2`): `n` total workers (`n - 1` persistent background threads plus caller).
    /// - `Some(0)`: rejected with [`StitchError::InvalidConfig`].
    pub fn set_worker_threads(&mut self, threads: Option<usize>) -> Result<(), StitchError> {
        if threads == Some(0) {
            return Err(StitchError::InvalidConfig(
                "worker_threads must be at least 1".into(),
            ));
        }
        if self.worker_threads != threads {
            self.worker_threads = threads;
            self.worker_pool = None;
        }
        Ok(())
    }

    /// Output dimensions `(width, height)` in pixels.
    pub fn output_dims(&self) -> (u32, u32) {
        (self.viewport_size.width, self.viewport_size.height)
    }

    /// Short backend name for logs and diagnostics.
    pub fn name(&self) -> &'static str {
        "cpu"
    }

    /// Configure source YUV colourimetry, matrix, range, and sample storage.
    pub fn set_source_color(&mut self, color: YuvColor) {
        if self.color != color {
            self.color = color;
            self.reset_temporal_color();
        }
    }

    /// Configure output colour transfer mode (passthrough or single-pass HDR-to-SDR tone-mapping).
    pub fn set_output_color_mode(&mut self, mode: OutputColorMode) {
        self.output_color_mode = mode;
    }

    /// Active single-pass linear color grade (`ColorGrade::IDENTITY` = disabled).
    ///
    /// In [`ColorGradeMode::Auto`], returns the most recently adapted grade.
    pub fn color_grade(&self) -> ColorGrade {
        match self.color_grade_mode {
            ColorGradeMode::Static(grade) => grade,
            ColorGradeMode::Auto => self
                .adaptive_color
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .controller
                .grade(),
        }
    }

    /// Configure a fixed single-pass linear color grade (validated before applying).
    pub fn set_color_grade(&mut self, grade: ColorGrade) -> Result<(), StitchError> {
        self.set_color_grade_mode(ColorGradeMode::Static(grade))
    }

    /// Active single-pass linear color grading mode (`Static` or `Auto`).
    pub fn color_grade_mode(&self) -> ColorGradeMode {
        self.color_grade_mode
    }

    /// Configure single-pass linear color grading mode (`Static` or `Auto`).
    pub fn set_color_grade_mode(&mut self, mode: ColorGradeMode) -> Result<(), StitchError> {
        let mode = mode
            .validated()
            .map_err(|e| StitchError::InvalidConfig(e.to_string()))?;
        if self.color_grade_mode != mode {
            self.color_grade_mode = mode;
            self.adaptive_color
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reset();
        }
        Ok(())
    }

    /// Reset temporal history for both adaptive color grading and dynamic color matching.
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
        self.color_match_mode
    }

    /// Enable or disable dynamic inter-camera exposure and color matching dynamically.
    ///
    /// Resets smoothed solver state to identity whenever the mode changes.
    pub fn set_color_match_mode(&mut self, mode: ColorMatchMode) {
        if self.color_match_mode != mode {
            self.color_match_mode = mode;
            self.color_match
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_mode(mode);
        }
    }

    pub(crate) fn apply_calibration(&mut self, calibration: Calibration) {
        self.fast_rig = build_fast_rig(&calibration);
        self.calib = calibration;
        self.calib_gen = self.calib_gen.wrapping_add(1);
        self.last_geom_key = None;
        self.cached_plan = None;
        self.color_match
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_calibration();
        self.adaptive_color
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_calibration();
    }

    /// Configure clockwise source camera rotations (`0`, `90`, `180`, `270` degrees).
    pub fn set_camera_rotations(&mut self, rotations: &[i32]) -> Result<(), StitchError> {
        let new_orientations = validate_camera_rotations(&self.stream_layout, rotations, true)
            .map_err(StitchError::InvalidConfig)?;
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

    /// Override the output projection chart (`Panini` / `Equirectangular` / `Cylinder`).
    pub fn set_output_chart_override(
        &mut self,
        chart: Option<SphericalMap>,
    ) -> Result<(), StitchError> {
        if let Some(c) = chart {
            c.validate()
                .map_err(|e| StitchError::InvalidConfig(e.to_string()))?;
        }
        self.output_chart_override = chart;
        Ok(())
    }

    pub(crate) fn has_output_chart_override(&self) -> bool {
        self.output_chart_override.is_some()
    }

    /// Stitch one NV12 frame set to tightly packed RGBA at the configured output size.
    pub fn stitch(
        &mut self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        self.stitch_nv12(planes, pose)
    }

    /// Stateless NV12 stitch to tightly packed RGBA at the configured output size.
    pub fn stitch_nv12(
        &self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        let chart = self
            .output_chart_override
            .unwrap_or(SphericalMap::Perspective(pose));
        self.stitch_chart_nv12(planes, chart)
    }

    /// Stateless YUV420P stitch to tightly packed RGBA at the configured output size.
    pub fn stitch_yuv(
        &self,
        planes: &[Yuv420pPlanes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        let chart = self
            .output_chart_override
            .unwrap_or(SphericalMap::Perspective(pose));
        self.stitch_chart_yuv(planes, chart)
    }

    /// Stateless 10-bit P010 stitch to tightly packed RGBA at the configured output size.
    pub fn stitch_p010(
        &self,
        planes: &[P010Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        let chart = self
            .output_chart_override
            .unwrap_or(SphericalMap::Perspective(pose));
        self.stitch_chart_p010(planes, chart)
    }

    fn active_color_match(&self) -> Option<&Mutex<CpuColorMatchState>> {
        (self.color_match_mode != ColorMatchMode::Off).then_some(&self.color_match)
    }

    fn grade_inputs(&self) -> (ColorGrade, Option<&Mutex<CpuAdaptiveColorState>>) {
        match self.color_grade_mode {
            ColorGradeMode::Static(grade) => (grade, None),
            ColorGradeMode::Auto => (ColorGrade::IDENTITY, Some(&self.adaptive_color)),
        }
    }

    fn needs_fast_color_samplers(&self) -> bool {
        matches!(self.color_grade_mode, ColorGradeMode::Auto)
            || (self.color_match_mode != ColorMatchMode::Off
                && matches!(self.calib.projection, Projection::CameraRig(_)))
    }

    /// Fast dynamic-viewport CPU render directly into a pre-sized packed `NV12` or planar `YUV420P` slice.
    #[cfg(test)]
    pub(crate) fn render_delivery_into(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
        delivery_dims: (u32, u32),
        delivery_color: YuvColor,
        format: PixelFormat,
        out: &mut [u8],
    ) -> Result<(), StitchError> {
        if !matches!(format, PixelFormat::Nv12 | PixelFormat::Yuv420p) {
            return Err(StitchError::InvalidConfig(format!(
                "CPU fast delivery only supports Nv12 or Yuv420p, got {format:?}"
            )));
        }
        let (dw, dh) = delivery_dims;
        if dw == 0
            || dh == 0
            || !dw.is_multiple_of(2)
            || !dh.is_multiple_of(2)
            || dw > self.viewport_size.width
            || dh > self.viewport_size.height
        {
            return Err(StitchError::InvalidConfig(format!(
                "invalid CPU delivery dimensions {dw}x{dh} for viewport {}x{}",
                self.viewport_size.width, self.viewport_size.height
            )));
        }
        let expected_bytes = (dw as usize)
            .checked_mul(dh as usize)
            .and_then(|p| (p / 2).checked_mul(3))
            .ok_or_else(|| StitchError::InvalidConfig("delivery dimensions overflow".into()))?;
        if out.len() != expected_bytes {
            return Err(StitchError::FrameSizeMismatch {
                expected: expected_bytes,
                actual: out.len(),
            });
        }
        let planes = HostOutputPlanesMut::from_packed(format, delivery_dims, out)
            .map_err(StitchError::InvalidConfig)?;
        self.render_delivery_into_planes(frames, pose, delivery_dims, delivery_color, planes)
    }

    /// Fast dynamic-viewport CPU render directly into strided `NV12` or planar `YUV420P` output planes.
    ///
    /// Preserves the exact `viewport_size` projection and crops trailing columns/rows to
    /// `delivery_dims`, matching the `stitch_rgba` + `rgba_to_nv12` contract without allocating
    /// a full-frame RGBA intermediate.
    pub(crate) fn render_delivery_into_planes(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
        delivery_dims: (u32, u32),
        delivery_color: YuvColor,
        out: HostOutputPlanesMut<'_>,
    ) -> Result<(), StitchError> {
        let format = out.pixel_format();
        if !matches!(format, PixelFormat::Nv12 | PixelFormat::Yuv420p) {
            return Err(StitchError::InvalidConfig(format!(
                "CPU fast delivery only supports Nv12 or Yuv420p, got {format:?}"
            )));
        }
        let (dw, dh) = delivery_dims;
        if dw == 0
            || dh == 0
            || !dw.is_multiple_of(2)
            || !dh.is_multiple_of(2)
            || dw > self.viewport_size.width
            || dh > self.viewport_size.height
        {
            return Err(StitchError::InvalidConfig(format!(
                "invalid CPU delivery dimensions {dw}x{dh} for viewport {}x{}",
                self.viewport_size.width, self.viewport_size.height
            )));
        }
        out.validate(delivery_dims, format)
            .map_err(StitchError::InvalidConfig)?;

        let chart = self
            .output_chart_override
            .unwrap_or(SphericalMap::Perspective(pose));

        match frames {
            FrameSet::Nv12(cams) => {
                let planes: Vec<Nv12Planes<'_>> = cams.iter().map(|c| c.as_planes()).collect();
                let conv = prepare_chart_inputs(
                    chart,
                    &self.stream_layout,
                    &self.calib,
                    planes.len(),
                    self.color,
                    YuvSampleFormat::Unorm8,
                )?;
                for (p, &(cw, ch)) in planes.iter().zip(&self.stream_layout.stream_sizes) {
                    p.validate((cw, ch))?;
                }
                let source_color = YuvColor {
                    samples: YuvSampleFormat::Unorm8,
                    ..self.color
                };
                let (color_matches, active_grade) = if self.needs_fast_color_samplers() {
                    let samplers: Vec<_> = planes
                        .iter()
                        .zip(&self.stream_layout.stream_sizes)
                        .enumerate()
                        .map(|(i, (p, &(cw, ch)))| {
                            let ori = self.orientations.get(i).copied().unwrap_or(0);
                            move |u, v| {
                                let (su, sv) = orient_uv(u, v, ori);
                                sample_nv12(p, cw, ch, su, sv, conv)
                            }
                        })
                        .collect();
                    self.prepare_fast_color_state(&samplers, source_color)
                } else {
                    (None, self.static_color_grade_fast())
                };
                self.dispatch_fast_delivery(
                    FastSourcePlanes::Nv12(&planes),
                    chart,
                    delivery_dims,
                    delivery_color,
                    active_grade,
                    color_matches.as_deref(),
                    out,
                );
            }
            FrameSet::Yuv420p(cams) => {
                let planes: Vec<Yuv420pPlanes<'_>> = cams.iter().map(|c| c.as_planes()).collect();
                let conv = prepare_chart_inputs(
                    chart,
                    &self.stream_layout,
                    &self.calib,
                    planes.len(),
                    self.color,
                    YuvSampleFormat::Unorm8,
                )?;
                for (p, &(cw, ch)) in planes.iter().zip(&self.stream_layout.stream_sizes) {
                    let (w, h) = (cw as usize, ch as usize);
                    let chroma = (w / 2) * (h / 2);
                    check_plane(p.y.len(), w * h)?;
                    check_plane(p.u.len(), chroma)?;
                    check_plane(p.v.len(), chroma)?;
                }
                let source_color = YuvColor {
                    samples: YuvSampleFormat::Unorm8,
                    ..self.color
                };
                let (color_matches, active_grade) = if self.needs_fast_color_samplers() {
                    let samplers: Vec<_> = planes
                        .iter()
                        .zip(&self.stream_layout.stream_sizes)
                        .enumerate()
                        .map(|(i, (p, &(cw, ch)))| {
                            let ori = self.orientations.get(i).copied().unwrap_or(0);
                            move |u, v| {
                                let (su, sv) = orient_uv(u, v, ori);
                                sample_yuv420p(p, cw, ch, su, sv, conv)
                            }
                        })
                        .collect();
                    self.prepare_fast_color_state(&samplers, source_color)
                } else {
                    (None, self.static_color_grade_fast())
                };
                self.dispatch_fast_delivery(
                    FastSourcePlanes::Yuv420p(&planes),
                    chart,
                    delivery_dims,
                    delivery_color,
                    active_grade,
                    color_matches.as_deref(),
                    out,
                );
            }
            FrameSet::P010(cams) => {
                let planes: Vec<P010Planes<'_>> = cams.iter().map(|c| c.as_planes()).collect();
                let conv = prepare_chart_inputs(
                    chart,
                    &self.stream_layout,
                    &self.calib,
                    planes.len(),
                    self.color,
                    YuvSampleFormat::P010,
                )?;
                for (p, &(cw, ch)) in planes.iter().zip(&self.stream_layout.stream_sizes) {
                    let (w, h) = (cw as usize, ch as usize);
                    check_plane(p.y.len(), w * h)?;
                    check_plane(p.uv.len(), w * (h / 2))?;
                }
                let source_color = YuvColor {
                    samples: YuvSampleFormat::P010,
                    ..self.color
                };
                let (color_matches, active_grade) = if self.needs_fast_color_samplers() {
                    let samplers: Vec<_> = planes
                        .iter()
                        .zip(&self.stream_layout.stream_sizes)
                        .enumerate()
                        .map(|(i, (p, &(cw, ch)))| {
                            let ori = self.orientations.get(i).copied().unwrap_or(0);
                            move |u, v| {
                                let (su, sv) = orient_uv(u, v, ori);
                                sample_p010(p, cw, ch, su, sv, conv)
                            }
                        })
                        .collect();
                    self.prepare_fast_color_state(&samplers, source_color)
                } else {
                    (None, self.static_color_grade_fast())
                };
                self.dispatch_fast_delivery(
                    FastSourcePlanes::P010(&planes),
                    chart,
                    delivery_dims,
                    delivery_color,
                    active_grade,
                    color_matches.as_deref(),
                    out,
                );
            }
            #[cfg(any(
                target_os = "linux",
                all(
                    feature = "gpu",
                    any(target_os = "macos", target_os = "ios", target_os = "windows")
                )
            ))]
            FrameSet::Native(_) => {
                return Err(StitchError::InvalidConfig(
                    "CPU delivery requires host-resident YUV420P, NV12, or P010 frames".into(),
                ));
            }
        }
        Ok(())
    }

    #[inline]
    fn static_color_grade_fast(&self) -> ColorGrade {
        match self.color_grade_mode {
            ColorGradeMode::Static(grade) => grade,
            ColorGradeMode::Auto => unreachable!("auto mode always evaluates samplers"),
        }
    }

    fn prepare_fast_color_state(
        &self,
        samplers: &[impl Fn(f64, f64) -> [f64; 3]],
        source_color: YuvColor,
    ) -> (Option<Vec<ColorMatchRgb>>, ColorGrade) {
        let disp_sizes: Vec<(u32, u32)> = self
            .stream_layout
            .stream_sizes
            .iter()
            .enumerate()
            .map(|(i, &sz)| {
                displayed_stream_size(sz, self.orientations.get(i).copied().unwrap_or(0))
            })
            .collect();

        let color_matches = if self.color_match_mode != ColorMatchMode::Off
            && let Projection::CameraRig(rig) = &self.calib.projection
        {
            let transforms = self
                .color_match
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prepare_transforms(rig, &self.calib, &self.stream_layout, &disp_sizes, samplers);
            transforms.iter().any(|t| !t.is_identity()).then(|| {
                transforms
                    .into_iter()
                    .map(ColorMatchRgb::from_transform)
                    .collect()
            })
        } else {
            None
        };

        let active_grade = match self.color_grade_mode {
            ColorGradeMode::Static(grade) => grade,
            ColorGradeMode::Auto => self
                .adaptive_color
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prepare_grade(
                    &self.calib,
                    &self.stream_layout,
                    &disp_sizes,
                    samplers,
                    source_color,
                ),
        };

        (color_matches, active_grade)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_fast_delivery(
        &mut self,
        sources: FastSourcePlanes<'_>,
        chart: SphericalMap,
        delivery_dims: (u32, u32),
        delivery_color: YuvColor,
        active_grade: ColorGrade,
        color_matches: Option<&[ColorMatchRgb]>,
        out: HostOutputPlanesMut<'_>,
    ) {
        let source_color = YuvColor {
            samples: sources.sample_format(),
            ..self.color
        };
        let color_key = (source_color, self.output_color_mode, active_grade);
        let needs_rebuild = self
            .prepared_output_color
            .as_ref()
            .is_none_or(|(k, _)| *k != color_key);
        if needs_rebuild {
            let prep = PreparedOutputColor::new(source_color, self.output_color_mode, active_grade);
            self.prepared_output_color = Some((color_key, prep));
        }

        let target_workers = self.worker_threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        });
        let pixels = (delivery_dims.0 as usize).saturating_mul(delivery_dims.1 as usize);
        if pixels >= PARALLEL_PIXEL_THRESHOLD && target_workers > 1 && self.worker_pool.is_none() {
            self.worker_pool = Some(CpuWorkerPool::new(target_workers));
        }

        let fast_realtime = self.render_quality == CpuRenderQuality::FastRealtime;
        let Some(geom) = FrameGeometry::new(
            &self.calib,
            self.fast_rig.as_ref(),
            self.viewport_size.clone(),
            delivery_dims,
            chart,
            &self.stream_layout,
            &self.orientations,
            fast_realtime,
        ) else {
            let (w, h) = (delivery_dims.0 as usize, delivery_dims.1 as usize);
            let black_y = if delivery_color.full_range { 0 } else { 16 };
            match out {
                HostOutputPlanesMut::Nv12 {
                    y,
                    y_stride,
                    uv,
                    uv_stride,
                } => {
                    for r in 0..h {
                        y[r * y_stride..r * y_stride + w].fill(black_y);
                    }
                    for r in 0..(h / 2) {
                        uv[r * uv_stride..r * uv_stride + w].fill(128);
                    }
                }
                HostOutputPlanesMut::Yuv420p {
                    y,
                    y_stride,
                    u,
                    u_stride,
                    v,
                    v_stride,
                } => {
                    for r in 0..h {
                        y[r * y_stride..r * y_stride + w].fill(black_y);
                    }
                    let cw = w / 2;
                    for r in 0..(h / 2) {
                        u[r * u_stride..r * u_stride + cw].fill(128);
                        v[r * v_stride..r * v_stride + cw].fill(128);
                    }
                }
                _ => unreachable!("CPU delivery validated as Nv12 or Yuv420p"),
            }
            return;
        };

        // Compact single-entry static-pose cache: zero overhead when pose moves every frame,
        // activates automatically on the 2nd consecutive identical pose/chart.
        let key = GeometryKey::new(
            self.calib_gen,
            chart,
            &self.viewport_size,
            delivery_dims,
            &self.orientations,
            &self.stream_layout,
            fast_realtime,
        );
        let cache_hit = self.cached_plan.as_ref().is_some_and(|p| p.key == key);
        if !cache_hit {
            if self.last_geom_key.as_ref() == Some(&key) {
                let stripe_count = (delivery_dims.1 as usize).div_ceil(TILE_SIZE as usize);
                let mut stripes = vec![Vec::new(); stripe_count];
                if let Some(pool) = self.worker_pool.as_mut()
                    && stripe_count > 1
                {
                    let queue = std::sync::Mutex::new(stripes.iter_mut().enumerate());
                    pool.for_each_task(stripe_count, |_| {
                        let next = {
                            let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
                            g.next()
                        };
                        if let Some((idx, dst)) = next {
                            let y0 = (idx as u32) * TILE_SIZE;
                            let sh = (delivery_dims.1 - y0).min(TILE_SIZE);
                            geom.plan_stripe(y0, sh, dst);
                        }
                    });
                } else {
                    for (idx, dst) in stripes.iter_mut().enumerate() {
                        let y0 = (idx as u32) * TILE_SIZE;
                        let sh = (delivery_dims.1 - y0).min(TILE_SIZE);
                        geom.plan_stripe(y0, sh, dst);
                    }
                }
                self.cached_plan = Some(CachedFramePlan {
                    key: key.clone(),
                    stripes,
                });
            } else {
                self.cached_plan = None;
                self.last_geom_key = Some(key);
            }
        }

        let output_color = &self
            .prepared_output_color
            .as_ref()
            .expect("prepared above")
            .1;
        let cached_stripes = self.cached_plan.as_ref().map(|p| p.stripes.as_slice());
        let pool = (pixels >= PARALLEL_PIXEL_THRESHOLD)
            .then_some(self.worker_pool.as_mut())
            .flatten();

        render_frame_delivery(
            &geom,
            sources,
            source_color,
            delivery_color,
            output_color,
            color_matches,
            self.render_quality,
            cached_stripes,
            pool,
            out,
        );
    }

    pub(crate) fn stitch_chart_nv12(
        &self,
        planes: &[Nv12Planes<'_>],
        chart: SphericalMap,
    ) -> Result<Vec<u8>, StitchError> {
        let (grade, adaptive) = self.grade_inputs();
        stitch_chart_rgba(
            planes,
            &self.stream_layout,
            &self.orientations,
            &self.calib,
            &self.viewport_size,
            chart,
            self.color,
            self.output_color_mode,
            grade,
            adaptive,
            self.active_color_match(),
        )
    }

    pub(crate) fn stitch_chart_yuv(
        &self,
        planes: &[Yuv420pPlanes<'_>],
        chart: SphericalMap,
    ) -> Result<Vec<u8>, StitchError> {
        let (grade, adaptive) = self.grade_inputs();
        stitch_chart_rgba_yuv420p(
            planes,
            &self.stream_layout,
            &self.orientations,
            &self.calib,
            &self.viewport_size,
            chart,
            self.color,
            self.output_color_mode,
            grade,
            adaptive,
            self.active_color_match(),
        )
    }

    pub(crate) fn stitch_chart_p010(
        &self,
        planes: &[P010Planes<'_>],
        chart: SphericalMap,
    ) -> Result<Vec<u8>, StitchError> {
        let (grade, adaptive) = self.grade_inputs();
        stitch_chart_rgba_p010(
            planes,
            &self.stream_layout,
            &self.orientations,
            &self.calib,
            &self.viewport_size,
            chart,
            self.color,
            self.output_color_mode,
            grade,
            adaptive,
            self.active_color_match(),
        )
    }
}

fn check_plane(plane_len: usize, expected: usize) -> Result<(), StitchError> {
    if plane_len != expected {
        return Err(StitchError::FrameSizeMismatch {
            expected,
            actual: plane_len,
        });
    }
    Ok(())
}

fn prepare_chart_inputs(
    chart: SphericalMap,
    layout: &StreamLayout,
    calib: &Calibration,
    plane_count: usize,
    color: YuvColor,
    samples: YuvSampleFormat,
) -> Result<YuvToRgb, StitchError> {
    chart
        .validate()
        .map_err(|e| StitchError::InvalidConfig(e.to_string()))?;
    layout
        .validate(calib.projection.camera_count(), true)
        .map_err(StitchError::InvalidConfig)?;
    if plane_count != layout.stream_count() {
        return Err(StitchError::InvalidConfig(format!(
            "stream layout expects {} physical stream(s) but {plane_count} frame(s) were supplied",
            layout.stream_count(),
        )));
    }
    for &(cw, ch) in &layout.stream_sizes {
        if cw < 2 || ch < 2 || !cw.is_multiple_of(2) || !ch.is_multiple_of(2) {
            return Err(StitchError::InvalidConfig(format!(
                "source dimensions must be positive and even, got {cw}x{ch}"
            )));
        }
    }
    Ok(YuvToRgb::new(YuvColor { samples, ..color }))
}

/// Map displayed stream UVs back to stored texture UVs.
/// SYNC_WITH: `shaders/video_sampling.wgsl` `orient_uv`.
#[inline]
fn orient_uv(u: f64, v: f64, ori: u32) -> (f64, f64) {
    match ori {
        1 => (1.0 - u, 1.0 - v),
        2 => (v, 1.0 - u),
        3 => (1.0 - v, u),
        _ => (u, v),
    }
}

/// Render one NV12 frame per physical stream through any [`SphericalMap`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn stitch_chart_rgba(
    planes: &[Nv12Planes<'_>],
    layout: &StreamLayout,
    orientations: &[u32],
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    color: YuvColor,
    mode: OutputColorMode,
    grade: ColorGrade,
    adaptive_color: Option<&Mutex<CpuAdaptiveColorState>>,
    color_match: Option<&Mutex<CpuColorMatchState>>,
) -> Result<Vec<u8>, StitchError> {
    let conv = prepare_chart_inputs(
        chart,
        layout,
        calib,
        planes.len(),
        color,
        YuvSampleFormat::Unorm8,
    )?;
    for (p, &(cw, ch)) in planes.iter().zip(&layout.stream_sizes) {
        p.validate((cw, ch))?;
    }
    let samplers: Vec<_> = planes
        .iter()
        .zip(&layout.stream_sizes)
        .enumerate()
        .map(|(i, (p, &(cw, ch)))| {
            let ori = orientations.get(i).copied().unwrap_or(0);
            move |u, v| {
                let (su, sv) = orient_uv(u, v, ori);
                sample_nv12(p, cw, ch, su, sv, conv)
            }
        })
        .collect();
    Ok(stitch_with_chart(
        calib,
        viewport_size,
        chart,
        layout,
        orientations,
        &samplers,
        color,
        mode,
        grade,
        adaptive_color,
        color_match,
    ))
}

/// Render one tightly packed YUV420P frame per physical stream through any [`SphericalMap`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn stitch_chart_rgba_yuv420p(
    planes: &[Yuv420pPlanes<'_>],
    layout: &StreamLayout,
    orientations: &[u32],
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    color: YuvColor,
    mode: OutputColorMode,
    grade: ColorGrade,
    adaptive_color: Option<&Mutex<CpuAdaptiveColorState>>,
    color_match: Option<&Mutex<CpuColorMatchState>>,
) -> Result<Vec<u8>, StitchError> {
    let conv = prepare_chart_inputs(
        chart,
        layout,
        calib,
        planes.len(),
        color,
        YuvSampleFormat::Unorm8,
    )?;
    for (p, &(cw, ch)) in planes.iter().zip(&layout.stream_sizes) {
        let (w, h) = (cw as usize, ch as usize);
        let chroma = (w / 2) * (h / 2);
        check_plane(p.y.len(), w * h)?;
        check_plane(p.u.len(), chroma)?;
        check_plane(p.v.len(), chroma)?;
    }
    let samplers: Vec<_> = planes
        .iter()
        .zip(&layout.stream_sizes)
        .enumerate()
        .map(|(i, (p, &(cw, ch)))| {
            let ori = orientations.get(i).copied().unwrap_or(0);
            move |u, v| {
                let (su, sv) = orient_uv(u, v, ori);
                sample_yuv420p(p, cw, ch, su, sv, conv)
            }
        })
        .collect();
    Ok(stitch_with_chart(
        calib,
        viewport_size,
        chart,
        layout,
        orientations,
        &samplers,
        color,
        mode,
        grade,
        adaptive_color,
        color_match,
    ))
}

/// Render one tightly packed 10-bit P010 frame per physical stream through any [`SphericalMap`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn stitch_chart_rgba_p010(
    planes: &[P010Planes<'_>],
    layout: &StreamLayout,
    orientations: &[u32],
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    color: YuvColor,
    mode: OutputColorMode,
    grade: ColorGrade,
    adaptive_color: Option<&Mutex<CpuAdaptiveColorState>>,
    color_match: Option<&Mutex<CpuColorMatchState>>,
) -> Result<Vec<u8>, StitchError> {
    let conv = prepare_chart_inputs(
        chart,
        layout,
        calib,
        planes.len(),
        color,
        YuvSampleFormat::P010,
    )?;
    for (p, &(cw, ch)) in planes.iter().zip(&layout.stream_sizes) {
        let (w, h) = (cw as usize, ch as usize);
        check_plane(p.y.len(), w * h)?;
        check_plane(p.uv.len(), w * (h / 2))?;
    }
    let samplers: Vec<_> = planes
        .iter()
        .zip(&layout.stream_sizes)
        .enumerate()
        .map(|(i, (p, &(cw, ch)))| {
            let ori = orientations.get(i).copied().unwrap_or(0);
            move |u, v| {
                let (su, sv) = orient_uv(u, v, ori);
                sample_p010(p, cw, ch, su, sv, conv)
            }
        })
        .collect();
    Ok(stitch_with_chart(
        calib,
        viewport_size,
        chart,
        layout,
        orientations,
        &samplers,
        color,
        mode,
        grade,
        adaptive_color,
        color_match,
    ))
}

/// Minimum output pixel count before spawning scoped worker threads for row bands.
const PARALLEL_PIXEL_THRESHOLD: usize = 65_536;

#[allow(clippy::too_many_arguments)]
fn stitch_with_chart(
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    layout: &StreamLayout,
    orientations: &[u32],
    samplers: &[impl Fn(f64, f64) -> [f64; 3] + Sync],
    color: YuvColor,
    mode: OutputColorMode,
    grade: ColorGrade,
    adaptive_color: Option<&Mutex<CpuAdaptiveColorState>>,
    color_match: Option<&Mutex<CpuColorMatchState>>,
) -> Vec<u8> {
    let active_grade = if let Some(ac) = adaptive_color {
        let disp_sizes: Vec<(u32, u32)> = layout
            .stream_sizes
            .iter()
            .enumerate()
            .map(|(i, &sz)| displayed_stream_size(sz, orientations.get(i).copied().unwrap_or(0)))
            .collect();
        ac.lock().unwrap_or_else(|e| e.into_inner()).prepare_grade(
            calib,
            layout,
            &disp_sizes,
            samplers,
            color,
        )
    } else {
        grade
    };
    let prepared_grade = active_grade.prepare(color, mode);
    if let crate::calibration::Projection::CameraRig(rig) = &calib.projection {
        stitch_camera_rig_rgba(
            rig,
            calib,
            viewport_size,
            chart,
            layout,
            orientations,
            samplers,
            color,
            mode,
            prepared_grade,
            color_match,
        )
    } else {
        let in_map = calib
            .projection
            .mono_map()
            .expect("non-rig projection is mono");
        stitch_mono_rgba(
            in_map,
            calib,
            viewport_size,
            chart,
            layout,
            orientations,
            samplers,
            color,
            mode,
            prepared_grade,
        )
    }
}

#[inline]
fn sample_rgss(
    fallback_uv: [f64; 2],
    (du_dx, dv_dx): (f64, f64),
    (du_dy, dv_dy): (f64, f64),
    (sx, sy): (f64, f64),
    tap_uv: impl Fn(f64, f64) -> Option<[f64; 2]>,
    sampler: &impl Fn(f64, f64) -> [f64; 3],
) -> [f64; 3] {
    let dx_sq = (du_dx * sx).powi(2) + (dv_dx * sy).powi(2);
    let dy_sq = (du_dy * sx).powi(2) + (dv_dy * sy).powi(2);
    let footprint_sq = dx_sq.max(dy_sq);
    if !footprint_sq.is_finite() || footprint_sq <= RGSS_MIN_SQ {
        return sampler(fallback_uv[0], fallback_uv[1]);
    }
    let inv_span = 1.0 / (RGSS_FULL_SQ - RGSS_MIN_SQ);
    let spread_x = ((dx_sq - RGSS_MIN_SQ) * inv_span).clamp(0.0, 1.0);
    let spread_y = ((dy_sq - RGSS_MIN_SQ) * inv_span).clamp(0.0, 1.0);
    let (sdu_dx, sdv_dx) = (du_dx * spread_x, dv_dx * spread_x);
    let (sdu_dy, sdv_dy) = (du_dy * spread_y, dv_dy * spread_y);
    let (mut acc, mut weight) = ([0.0f64; 3], 0.0f64);
    for (ox, oy) in RGSS_OFFSETS {
        if let Some([tu, tv]) = tap_uv(ox * sdu_dx + oy * sdu_dy, ox * sdv_dx + oy * sdv_dy) {
            let c = sampler(tu, tv);
            for k in 0..3 {
                acc[k] += c[k];
            }
            weight += 1.0;
        }
    }
    if weight > 0.0 {
        acc.map(|v| v / weight)
    } else {
        sampler(fallback_uv[0], fallback_uv[1])
    }
}

#[inline]
fn clamped_tap(center: [f64; 2], uv_clamp: [f64; 4], du: f64, dv: f64) -> Option<[f64; 2]> {
    let (tu, tv) = (center[0] + du, center[1] + dv);
    (tu >= uv_clamp[0] && tu <= uv_clamp[2] && tv >= uv_clamp[1] && tv <= uv_clamp[3])
        .then_some([tu, tv])
}

#[inline]
fn finite_diff(
    ndc: [f64; 2],
    step: [f64; 2],
    eval: impl Fn([f64; 2]) -> Option<[f64; 2]>,
    diff: impl Fn([f64; 2], [f64; 2]) -> (f64, f64),
    center: [f64; 2],
) -> (f64, f64) {
    let (du, dv) = if let Some(p) = eval([ndc[0] + step[0], ndc[1] + step[1]]) {
        diff(p, center)
    } else if let Some(m) = eval([ndc[0] - step[0], ndc[1] - step[1]]) {
        diff(center, m)
    } else {
        return (0.0, 0.0);
    };
    (du * 4.0, dv * 4.0)
}

fn black_rgba(out_w: u32, out_h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (out_w * out_h * 4) as usize];
    for px in out.chunks_exact_mut(4) {
        px[3] = 255;
    }
    out
}

fn render_rows(
    out_w: u32,
    out_h: u32,
    parallel: bool,
    render_pixel: impl Fn(u32, u32) -> [f64; 3] + Sync,
) -> Vec<u8> {
    let pixels = (out_w as usize).saturating_mul(out_h as usize);
    let workers = if parallel && pixels >= PARALLEL_PIXEL_THRESHOLD {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(out_h as usize)
    } else {
        1
    };
    render_rows_with_spawn_limit(out_w, out_h, workers, usize::MAX, render_pixel)
}

fn render_rows_with_spawn_limit(
    out_w: u32,
    out_h: u32,
    workers: usize,
    max_spawns: usize,
    render_pixel: impl Fn(u32, u32) -> [f64; 3] + Sync,
) -> Vec<u8> {
    if out_w == 0 || out_h == 0 {
        return Vec::new();
    }
    let row_bytes = (out_w as usize) * 4;
    let mut out = vec![0u8; row_bytes * (out_h as usize)];
    let render_ref = &render_pixel;
    let fill_band = |start_row: u32, band: &mut [u8]| {
        for (local_y, row) in band.chunks_exact_mut(row_bytes).enumerate() {
            let py = start_row + local_y as u32;
            for px in 0..out_w {
                let rgb = render_ref(px, py);
                write_rgba(row, (px as usize) * 4, rgb);
            }
        }
    };
    if workers <= 1 {
        fill_band(0, &mut out);
        return out;
    }
    let rows_per_band = (out_h as usize).div_ceil(workers);
    let band_bytes = rows_per_band * row_bytes;
    let bands = std::sync::Mutex::new(out.chunks_mut(band_bytes).enumerate());
    let run_worker = || loop {
        let next = {
            let mut guard = bands.lock().unwrap_or_else(|e| e.into_inner());
            guard.next()
        };
        let Some((idx, band)) = next else {
            break;
        };
        fill_band((idx * rows_per_band) as u32, band);
    };
    std::thread::scope(|scope| {
        for spawned in 0..workers.saturating_sub(1) {
            if spawned >= max_spawns
                || std::thread::Builder::new()
                    .spawn_scoped(scope, run_worker)
                    .is_err()
            {
                break;
            }
        }
        run_worker();
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn stitch_camera_rig_rgba(
    rig: &crate::projection::CameraRig,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    layout: &StreamLayout,
    orientations: &[u32],
    samplers: &[impl Fn(f64, f64) -> [f64; 3] + Sync],
    color: YuvColor,
    mode: OutputColorMode,
    grade: PreparedColorGrade,
    color_match: Option<&Mutex<CpuColorMatchState>>,
) -> Vec<u8> {
    stitch_camera_rig_rgba_inner(
        rig,
        calib,
        viewport_size,
        chart,
        layout,
        orientations,
        samplers,
        color,
        mode,
        grade,
        color_match,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn stitch_camera_rig_rgba_inner(
    rig: &crate::projection::CameraRig,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    chart: SphericalMap,
    layout: &StreamLayout,
    orientations: &[u32],
    samplers: &[impl Fn(f64, f64) -> [f64; 3] + Sync],
    color: YuvColor,
    mode: OutputColorMode,
    grade: PreparedColorGrade,
    color_match: Option<&Mutex<CpuColorMatchState>>,
    parallel: bool,
) -> Vec<u8> {
    let (out_w, out_h) = (viewport_size.width, viewport_size.height);
    let Some(prep_chart) = chart.prepare(f64::from(out_w) / f64::from(out_h)) else {
        return black_rgba(out_w, out_h);
    };
    let prep_rig = rig.prepare(&calib.lenses, &calib.framing);
    let disp_sizes: Vec<(u32, u32)> = layout
        .stream_sizes
        .iter()
        .enumerate()
        .map(|(i, &sz)| displayed_stream_size(sz, orientations.get(i).copied().unwrap_or(0)))
        .collect();
    let color_transforms: Option<Vec<CameraColorTransform>> = color_match.and_then(|cm| {
        let transforms = cm
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prepare_transforms(rig, calib, layout, &disp_sizes, samplers);
        transforms
            .iter()
            .any(|t| !t.is_identity())
            .then_some(transforms)
    });
    let clamps: Vec<[f64; 4]> = layout
        .cameras
        .iter()
        .map(|b| b.uv_clamp_f64(disp_sizes[b.stream]))
        .collect();
    let (dx_ndc, dy_ndc) = (0.5 / f64::from(out_w), -0.5 / f64::from(out_h));

    let sample_raw = |s: crate::projection::camera_rig::RigSample, ndc: [f64; 2]| -> [f64; 3] {
        let binding = layout.cameras[s.camera];
        let disp = disp_sizes[binding.stream];
        let uv0 = binding.map_uv(s.uv[0], s.uv[1], disp);
        let project = |p: [f64; 2]| {
            prep_chart
                .ndc_to_ray(p)
                .and_then(|r| prep_rig.project_camera(s.camera, r))
                .map(|uv| binding.map_uv(uv[0], uv[1], disp))
        };
        let sub = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0], a[1] - b[1]);
        sample_rgss(
            uv0,
            finite_diff(ndc, [dx_ndc, 0.0], project, sub, uv0),
            finite_diff(ndc, [0.0, dy_ndc], project, sub, uv0),
            (f64::from(disp.0), f64::from(disp.1)),
            |du, dv| clamped_tap(uv0, clamps[s.camera], du, dv),
            &samplers[binding.stream],
        )
    };

    if let Some(transforms) = color_transforms.as_deref() {
        let sample_cam = |s: crate::projection::camera_rig::RigSample, ndc: [f64; 2]| -> [f64; 3] {
            let rgb = apply_color_transfer_f64(sample_raw(s, ndc), transforms[s.camera]);
            apply_output_color_prepared(rgb, color, mode, grade)
        };
        render_rows(out_w, out_h, parallel, |px, py| {
            let ndc = viewport_size.pixel_ndc(px, py);
            match prep_chart.ndc_to_ray(ndc).map(|ray| prep_rig.eval_ray(ray)) {
                Some(crate::projection::camera_rig::RigEval::Single(s)) => sample_cam(s, ndc),
                Some(crate::projection::camera_rig::RigEval::Blend { samples, count }) => {
                    let mut acc = [0.0; 3];
                    for &s in &samples[..count] {
                        let c = sample_cam(s, ndc);
                        for k in 0..3 {
                            acc[k] += c[k] * s.weight;
                        }
                    }
                    acc
                }
                _ => [0.0; 3],
            }
        })
    } else {
        let sample_cam = |s: crate::projection::camera_rig::RigSample, ndc: [f64; 2]| -> [f64; 3] {
            apply_output_color_prepared(sample_raw(s, ndc), color, mode, grade)
        };
        render_rows(out_w, out_h, parallel, |px, py| {
            let ndc = viewport_size.pixel_ndc(px, py);
            match prep_chart.ndc_to_ray(ndc).map(|ray| prep_rig.eval_ray(ray)) {
                Some(crate::projection::camera_rig::RigEval::Single(s)) => sample_cam(s, ndc),
                Some(crate::projection::camera_rig::RigEval::Blend { samples, count }) => {
                    let mut acc = [0.0; 3];
                    for &s in &samples[..count] {
                        let c = sample_cam(s, ndc);
                        for k in 0..3 {
                            acc[k] += c[k] * s.weight;
                        }
                    }
                    acc
                }
                _ => [0.0; 3],
            }
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn stitch_mono_rgba(
    in_map: SphericalMap,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    out_map: SphericalMap,
    layout: &StreamLayout,
    orientations: &[u32],
    samplers: &[impl Fn(f64, f64) -> [f64; 3] + Sync],
    color: YuvColor,
    mode: OutputColorMode,
    grade: PreparedColorGrade,
) -> Vec<u8> {
    stitch_mono_rgba_inner(
        in_map,
        calib,
        viewport_size,
        out_map,
        layout,
        orientations,
        samplers,
        color,
        mode,
        grade,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn stitch_mono_rgba_inner(
    in_map: SphericalMap,
    calib: &Calibration,
    viewport_size: &ViewportSize,
    out_map: SphericalMap,
    layout: &StreamLayout,
    orientations: &[u32],
    samplers: &[impl Fn(f64, f64) -> [f64; 3] + Sync],
    color: YuvColor,
    mode: OutputColorMode,
    grade: PreparedColorGrade,
    parallel: bool,
) -> Vec<u8> {
    let (out_w, out_h) = (viewport_size.width, viewport_size.height);
    let (Some(prep_out), Some(prep_in)) = (
        out_map.prepare(f64::from(out_w) / f64::from(out_h)),
        in_map.prepare(1.0),
    ) else {
        return black_rgba(out_w, out_h);
    };
    let r_w2s = crate::projection::camera_rig::framing_world_to_rig(&calib.framing);
    let binding = layout.cameras[0];
    let ori = orientations.get(binding.stream).copied().unwrap_or(0);
    let disp = displayed_stream_size(layout.stream_sizes[binding.stream], ori);
    let sampler = &samplers[binding.stream];
    let (u_scale, v_scale) = binding.uv_scale_f64(disp);
    let uv_clamp = binding.uv_clamp_f64(disp);
    let wraps_360 = prep_in.wraps_360();
    let full_width_wrap = wraps_360 && u_scale >= 1.0 - 1e-6;
    let (w, h) = (f64::from(disp.0), f64::from(disp.1));
    let (dx_ndc, dy_ndc) = (0.5 / f64::from(out_w), -0.5 / f64::from(out_h));
    let eval_local = |ndc: [f64; 2]| prep_in.ray_to_uv(r_w2s * prep_out.ndc_to_ray(ndc)?);
    let diff_uv = |a: [f64; 2], b: [f64; 2]| -> (f64, f64) {
        if wraps_360 {
            let mut du = a[0] - b[0];
            if du.abs() > 0.5 {
                du -= du.round();
            }
            (du, a[1] - b[1])
        } else {
            let (ma, mb) = (
                binding.map_uv(a[0], a[1], disp),
                binding.map_uv(b[0], b[1], disp),
            );
            (ma[0] - mb[0], ma[1] - mb[1])
        }
    };

    render_rows(out_w, out_h, parallel, |px, py| {
        let ndc = viewport_size.pixel_ndc(px, py);
        if let Some(center) = eval_local(ndc) {
            let local = [
                if wraps_360 {
                    center[0].rem_euclid(1.0)
                } else {
                    center[0]
                },
                center[1],
            ];
            let mapped_clamped = binding.map_uv(local[0], local[1], disp);
            let mapped = if full_width_wrap {
                [local[0], mapped_clamped[1]]
            } else {
                mapped_clamped
            };
            let d_x = finite_diff(ndc, [dx_ndc, 0.0], eval_local, diff_uv, center);
            let d_y = finite_diff(ndc, [0.0, dy_ndc], eval_local, diff_uv, center);
            let texel_scale = if wraps_360 {
                (u_scale * w, v_scale * h)
            } else {
                (w, h)
            };
            let rgb = sample_rgss(
                mapped,
                d_x,
                d_y,
                texel_scale,
                |du, dv| {
                    if !wraps_360 {
                        clamped_tap(mapped, uv_clamp, du, dv)
                    } else {
                        let tv = mapped[1] + dv * v_scale;
                        (tv >= uv_clamp[1] && tv <= uv_clamp[3]).then(|| {
                            let lu = (local[0] + du).rem_euclid(1.0);
                            let tu = if full_width_wrap {
                                lu
                            } else {
                                binding.map_uv(lu, local[1], disp)[0]
                            };
                            [tu, tv]
                        })
                    }
                },
                sampler,
            );
            apply_output_color_prepared(rgb, color, mode, grade)
        } else {
            [0.0; 3]
        }
    })
}

#[inline]
fn write_rgba(out: &mut [u8], offset: usize, rgb: [f64; 3]) {
    for (k, &v) in rgb.iter().enumerate() {
        out[offset + k] = to_u8(v);
    }
    out[offset + 3] = 255;
}

#[inline]
fn bilinear_coords(w: usize, h: usize, fx: f64, fy: f64) -> (usize, usize, usize, usize, f64, f64) {
    let (fx, fy) = (fx.clamp(0.0, (w - 1) as f64), fy.clamp(0.0, (h - 1) as f64));
    // `fx` and `fy` are finite and non-negative, so truncation equals `floor()` without `libm::floor`.
    let (x0, y0) = (fx as usize, fy as usize);
    (
        x0,
        y0,
        (x0 + 1).min(w - 1),
        (y0 + 1).min(h - 1),
        fx - x0 as f64,
        fy - y0 as f64,
    )
}

#[inline]
fn bilerp(w: usize, h: usize, fx: f64, fy: f64, p: impl Fn(usize, usize) -> f64) -> f64 {
    let (x0, y0, x1, y1, dx, dy) = bilinear_coords(w, h, fx, fy);
    let top = p(x0, y0) * (1.0 - dx) + p(x1, y0) * dx;
    let bot = p(x0, y1) * (1.0 - dx) + p(x1, y1) * dx;
    top * (1.0 - dy) + bot * dy
}

#[inline]
fn sample_nv12(p: &Nv12Planes, cw: u32, ch: u32, u: f64, v: f64, conv: YuvToRgb) -> [f64; 3] {
    let (w, h) = (cw as usize, ch as usize);
    let (uw, uh) = (w / 2, h / 2);
    let (ys, uvs) = (p.y_stride, p.uv_stride);
    let (ux, vy) = (u * uw as f64 - 0.5, v * uh as f64 - 0.5);
    let y = bilerp(w, h, u * w as f64 - 0.5, v * h as f64 - 0.5, |x, y| {
        p.y[y * ys + x] as f64
    }) / 255.0;
    let cb = bilerp(uw, uh, ux, vy, |x, y| p.uv[y * uvs + x * 2] as f64) / 255.0;
    let cr = bilerp(uw, uh, ux, vy, |x, y| p.uv[y * uvs + x * 2 + 1] as f64) / 255.0;
    conv.convert(y, cb, cr)
}

#[inline]
fn sample_yuv420p(p: &Yuv420pPlanes, cw: u32, ch: u32, u: f64, v: f64, conv: YuvToRgb) -> [f64; 3] {
    let (w, h) = (cw as usize, ch as usize);
    let (uw, uh) = (w / 2, h / 2);
    let (ux, vy) = (u * uw as f64 - 0.5, v * uh as f64 - 0.5);
    let y = bilerp(w, h, u * w as f64 - 0.5, v * h as f64 - 0.5, |x, y| {
        p.y[y * w + x] as f64
    }) / 255.0;
    let cb = bilerp(uw, uh, ux, vy, |x, y| p.u[y * uw + x] as f64) / 255.0;
    let cr = bilerp(uw, uh, ux, vy, |x, y| p.v[y * uw + x] as f64) / 255.0;
    conv.convert(y, cb, cr)
}

#[inline]
fn sample_p010(p: &P010Planes, cw: u32, ch: u32, u: f64, v: f64, conv: YuvToRgb) -> [f64; 3] {
    let (w, h) = (cw as usize, ch as usize);
    let (uw, uh) = (w / 2, h / 2);
    let (ux, vy) = (u * uw as f64 - 0.5, v * uh as f64 - 0.5);
    let y = bilerp(w, h, u * w as f64 - 0.5, v * h as f64 - 0.5, |x, y| {
        f64::from(p.y[y * w + x])
    }) / 65535.0;
    let cb = bilerp(uw, uh, ux, vy, |x, y| f64::from(p.uv[y * w + x * 2])) / 65535.0;
    let cr = bilerp(uw, uh, ux, vy, |x, y| f64::from(p.uv[y * w + x * 2 + 1])) / 65535.0;
    conv.convert(y, cb, cr)
}

#[inline]
fn to_u8(v: f64) -> u8 {
    (v * 255.0).round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_samplers_and_stacked_tiles_avoid_bleed() {
        assert_eq!(
            (to_u8(0.0), to_u8(0.5), to_u8(1.0), to_u8(2.0)),
            (0, 128, 255, 255)
        );
        let y: Vec<u8> = (0..64).map(|i| 16 + i * 3).collect();
        let u: Vec<u8> = (0..16).map(|i| 20 + i * 10).collect();
        let v: Vec<u8> = (0..16).map(|i| 230 - i * 9).collect();
        let uv: Vec<u8> = u.iter().zip(&v).flat_map(|(&a, &b)| [a, b]).collect();
        let (nv, yuv) = (
            Nv12Planes::packed(8, &y, &uv),
            Yuv420pPlanes {
                y: &y,
                u: &u,
                v: &v,
            },
        );
        for full_range in [false, true] {
            let conv = YuvToRgb::new(YuvColor {
                full_range,
                ..Default::default()
            });
            for (px, py) in [
                (0.0, 0.0),
                (0.13, 0.19),
                (0.5, 0.5),
                (0.81, 0.93),
                (1.0, 1.0),
            ] {
                let (a, b) = (
                    sample_nv12(&nv, 8, 8, px, py, conv),
                    sample_yuv420p(&yuv, 8, 8, px, py, conv),
                );
                assert!((0..3).all(|k| (a[k] - b[k]).abs() < 1e-9));
            }
        }
        let lens = crate::calibration::Lens::fisheye(64, 64, 40.0, 40.0, 32.0, 32.0, [0.0; 4]);
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            crate::projection::CameraRig::dual_yaw(70.0_f64.to_radians(), 0.02),
            crate::calibration::Framing::default(),
        );
        let layout = StreamLayout::stacked_grid(64, 64, 2, 1, 2).unwrap();
        let mut sy = vec![40u8; 64 * 128];
        sy[..64 * 64].fill(220);
        let mut suv = vec![128u8; 64 * 64];
        for r in 0..64 {
            let (cu, cv) = if r < 32 { (90, 220) } else { (220, 90) };
            for c in 0..32 {
                suv[r * 64 + c * 2] = cu;
                suv[r * 64 + c * 2 + 1] = cv;
            }
        }
        let rgba = stitch_chart_rgba(
            &[Nv12Planes::packed(64, &sy, &suv)],
            &layout,
            &[0],
            &cal,
            &ViewportSize {
                width: 64,
                height: 32,
            },
            SphericalMap::Perspective(RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 50.0,
            }),
            YuvColor::default(),
            OutputColorMode::Passthrough,
            ColorGrade::IDENTITY,
            None,
            None,
        )
        .unwrap();
        let (l, r) = (&rgba[(16 * 64 + 8) * 4..], &rgba[(16 * 64 + 55) * 4..]);
        assert!(l[0] > 200 && l[2] < 180 && r[2] > 120 && r[0] < 60);
    }

    #[test]
    fn parallel_cpu_stitch_matches_single_threaded_bit_for_bit() {
        let lens = crate::calibration::Lens::fisheye(64, 64, 40.0, 40.0, 32.0, 32.0, [0.0; 4]);
        let rig = crate::projection::CameraRig::dual_yaw(70.0_f64.to_radians(), 0.08);
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            rig.clone(),
            crate::calibration::Framing::default(),
        );
        let layout = StreamLayout::separate(vec![(64, 64), (64, 64)]);
        let y0: Vec<u8> = (0..64 * 64).map(|i| ((i * 17) % 220 + 16) as u8).collect();
        let y1: Vec<u8> = (0..64 * 64).map(|i| ((i * 29) % 220 + 16) as u8).collect();
        let uv0 = vec![96u8; 64 * 32];
        let uv1 = vec![160u8; 64 * 32];
        let planes = [
            Nv12Planes::packed(64, &y0, &uv0),
            Nv12Planes::packed(64, &y1, &uv1),
        ];
        let conv = YuvToRgb::new(YuvColor::default());
        let samplers: Vec<_> = planes
            .iter()
            .zip(&layout.stream_sizes)
            .map(|(p, &(cw, ch))| move |u, v| sample_nv12(p, cw, ch, u, v, conv))
            .collect();
        // Exceed PARALLEL_PIXEL_THRESHOLD (320 * 256 = 81_920 pixels).
        let vp = ViewportSize {
            width: 320,
            height: 256,
        };
        let chart = SphericalMap::Perspective(RenderPose {
            yaw: 0.05,
            pitch: -0.02,
            fov_degrees: 55.0,
        });
        for grade in [
            ColorGrade::IDENTITY,
            crate::render::color::ColorGradePreset::Dramatic
                .static_grade()
                .unwrap(),
        ] {
            let prepared = grade.prepare(YuvColor::default(), OutputColorMode::Passthrough);
            let par = stitch_camera_rig_rgba_inner(
                &rig,
                &cal,
                &vp,
                chart,
                &layout,
                &[0, 0],
                &samplers,
                YuvColor::default(),
                OutputColorMode::Passthrough,
                prepared,
                None,
                true,
            );
            let seq = stitch_camera_rig_rgba_inner(
                &rig,
                &cal,
                &vp,
                chart,
                &layout,
                &[0, 0],
                &samplers,
                YuvColor::default(),
                OutputColorMode::Passthrough,
                prepared,
                None,
                false,
            );
            assert_eq!(par, seq);
        }

        let cyl_map =
            SphericalMap::Cylinder(crate::projection::Cylinder::symmetric_deg(180.0, 90.0));
        let mono_cal = Calibration::new(
            vec![crate::calibration::Lens::flat(64, 64)],
            crate::projection::Cylinder::symmetric_deg(180.0, 90.0),
            crate::calibration::Framing::default(),
        );
        let mono_layout = StreamLayout::separate(vec![(64, 64)]);
        for grade in [
            ColorGrade::IDENTITY,
            crate::render::color::ColorGradePreset::Dramatic
                .static_grade()
                .unwrap(),
        ] {
            let prepared = grade.prepare(YuvColor::default(), OutputColorMode::Passthrough);
            let mono_par = stitch_mono_rgba_inner(
                cyl_map,
                &mono_cal,
                &vp,
                chart,
                &mono_layout,
                &[0],
                &samplers[..1],
                YuvColor::default(),
                OutputColorMode::Passthrough,
                prepared,
                true,
            );
            let mono_seq = stitch_mono_rgba_inner(
                cyl_map,
                &mono_cal,
                &vp,
                chart,
                &mono_layout,
                &[0],
                &samplers[..1],
                YuvColor::default(),
                OutputColorMode::Passthrough,
                prepared,
                false,
            );
            assert_eq!(mono_par, mono_seq);
        }
    }

    #[test]
    fn render_rows_falls_back_inline_when_thread_spawn_is_limited() {
        let pixel = |x: u32, y: u32| {
            [
                f64::from(x % 251) / 255.0,
                f64::from(y % 251) / 255.0,
                f64::from((x ^ y) % 251) / 255.0,
            ]
        };
        let expected = render_rows_with_spawn_limit(319, 257, 1, 0, pixel);
        // Zero workers spawned (total thread exhaustion) and partial spawn failure both match.
        assert_eq!(
            render_rows_with_spawn_limit(319, 257, 8, 0, pixel),
            expected
        );
        assert_eq!(
            render_rows_with_spawn_limit(319, 257, 8, 2, pixel),
            expected
        );
        assert_eq!(
            render_rows_with_spawn_limit(319, 257, 8, usize::MAX, pixel),
            expected
        );
        assert!(render_rows_with_spawn_limit(0, 16, 4, 4, pixel).is_empty());
        assert!(render_rows_with_spawn_limit(16, 0, 4, 4, pixel).is_empty());
    }

    #[test]
    fn render_rows_executes_bands_concurrently_across_workers() {
        use std::sync::{Condvar, Mutex};
        use std::time::{Duration, Instant};

        #[derive(Default)]
        struct Rendezvous {
            active: usize,
            max_active: usize,
            met: bool,
            timed_out: bool,
        }

        let state = Mutex::new(Rendezvous::default());
        let cv = Condvar::new();
        let timeout = Duration::from_secs(2);

        let rgba = render_rows_with_spawn_limit(4, 4, 2, 2, |x, y| {
            // Rendezvous on the first pixel of each of the two 2-row bands (y=0 and y=2).
            // Holding the band-queue mutex across `fill_band` would serialize workers and
            // trip the bounded timeout rather than hanging.
            if x == 0 && (y == 0 || y == 2) {
                let mut guard = state.lock().unwrap();
                guard.active += 1;
                guard.max_active = guard.max_active.max(guard.active);
                if guard.active >= 2 {
                    guard.met = true;
                    cv.notify_all();
                } else {
                    let deadline = Instant::now() + timeout;
                    while !guard.met && !guard.timed_out {
                        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                            guard.timed_out = true;
                            break;
                        };
                        let (next, res) = cv.wait_timeout(guard, rem).unwrap();
                        guard = next;
                        if res.timed_out() && !guard.met {
                            guard.timed_out = true;
                            break;
                        }
                    }
                }
                guard.active -= 1;
            }
            [f64::from(x) / 3.0, f64::from(y) / 3.0, 0.5]
        });

        let final_state = state.lock().unwrap();
        assert!(
            final_state.met && !final_state.timed_out && final_state.max_active >= 2,
            "CPU workers were serialized (max_active={}, met={}, timed_out={})",
            final_state.max_active,
            final_state.met,
            final_state.timed_out
        );
        assert_eq!(rgba.len(), 4 * 4 * 4);
        assert_eq!(rgba[(3 * 4 + 3) * 4..][..4], [255, 255, 128, 255]);
    }

    fn y_psnr_and_max_diffs(
        ref_nv12: &[u8],
        cand_nv12: &[u8],
        w: usize,
        h: usize,
    ) -> (f64, u8, u8) {
        assert_eq!(ref_nv12.len(), cand_nv12.len());
        let y_len = w * h;
        let mut sse_y = 0.0_f64;
        let mut max_y = 0u8;
        for (&a, &b) in ref_nv12[..y_len].iter().zip(&cand_nv12[..y_len]) {
            let d = a.abs_diff(b);
            max_y = max_y.max(d);
            sse_y += f64::from(d) * f64::from(d);
        }
        let mut max_uv = 0u8;
        for (&a, &b) in ref_nv12[y_len..].iter().zip(&cand_nv12[y_len..]) {
            max_uv = max_uv.max(a.abs_diff(b));
        }
        let mse = sse_y / y_len as f64;
        let psnr = if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0_f64 * 255.0 / mse).log10()
        };
        (psnr, max_y, max_uv)
    }

    fn uv_psnr(ref_nv12: &[u8], cand_nv12: &[u8], w: usize, h: usize) -> f64 {
        let y_len = w * h;
        let uv_len = ref_nv12.len() - y_len;
        let mut sse_uv = 0.0_f64;
        for (&a, &b) in ref_nv12[y_len..].iter().zip(&cand_nv12[y_len..]) {
            let d = f64::from(a.abs_diff(b));
            sse_uv += d * d;
        }
        let mse = sse_uv / uv_len as f64;
        if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0_f64 * 255.0 / mse).log10()
        }
    }

    #[test]
    fn fast_delivery_matches_oracle_across_modes_formats_rotations_and_moving_poses() {
        use crate::projection::{CameraRig, Cylinder, Equirectangular, Panini, RigCamera};
        use crate::render::color::{
            ColorGradePreset, ColorPrimaries, ColorTransfer, ToneMapOperator, YuvMatrix,
        };
        use crate::render::nv12_cpu::{nv12_dims, rgba_to_nv12_with_color_into};
        use crate::source::{Nv12Data, P010Data, Yuv420pData};
        use std::sync::Arc;

        let make_textured_nv12 = |w: u32, h: u32, phase: f64| {
            let y: Vec<u8> = (0..h)
                .flat_map(|j| {
                    (0..w).map(move |i| {
                        (126.0
                            + 75.0 * (i as f64 * 0.045 + phase).sin()
                            + 35.0 * (j as f64 * 0.035).cos())
                        .clamp(16.0, 235.0) as u8
                    })
                })
                .collect();
            let mut uv = vec![128u8; (w * (h / 2)) as usize];
            for j in 0..h / 2 {
                for i in (0..w).step_by(2) {
                    uv[(j * w + i) as usize] =
                        (128.0 + 40.0 * (i as f64 * 0.03 + phase).sin()).clamp(16.0, 240.0) as u8;
                    uv[(j * w + i + 1) as usize] =
                        (128.0 + 40.0 * (j as f64 * 0.04 + phase).cos()).clamp(16.0, 240.0) as u8;
                }
            }
            Arc::new(Nv12Data::new((w, h), y, uv).unwrap())
        };

        let check_case = |label: &str,
                          exec: &mut CpuExecutor,
                          frame: &FrameSet,
                          pose: RenderPose,
                          delivery_color: YuvColor,
                          min_psnr: f64| {
            let (ow, oh) = exec.output_dims();
            let (dw, dh) = nv12_dims(ow, oh);
            let oracle_rgba = match frame {
                FrameSet::Nv12(cams) => {
                    let p: Vec<_> = cams.iter().map(|c| c.as_planes()).collect();
                    exec.stitch_nv12(&p, pose).unwrap()
                }
                FrameSet::Yuv420p(cams) => {
                    let p: Vec<_> = cams.iter().map(|c| c.as_planes()).collect();
                    exec.stitch_yuv(&p, pose).unwrap()
                }
                FrameSet::P010(cams) => {
                    let p: Vec<_> = cams.iter().map(|c| c.as_planes()).collect();
                    exec.stitch_p010(&p, pose).unwrap()
                }
                #[cfg(any(
                    target_os = "linux",
                    all(
                        feature = "gpu",
                        any(target_os = "macos", target_os = "ios", target_os = "windows")
                    )
                ))]
                FrameSet::Native(_) => unreachable!(),
            };
            let mut oracle_nv12 = Vec::new();
            rgba_to_nv12_with_color_into(
                &oracle_rgba,
                ow,
                dw,
                dh,
                delivery_color,
                &mut oracle_nv12,
            )
            .unwrap();

            let mut fast_nv12 = vec![0u8; oracle_nv12.len()];
            exec.render_delivery_into(
                frame,
                pose,
                (dw, dh),
                delivery_color,
                PixelFormat::Nv12,
                &mut fast_nv12,
            )
            .unwrap();
            let (psnr, max_y, max_uv) =
                y_psnr_and_max_diffs(&oracle_nv12, &fast_nv12, dw as usize, dh as usize);
            let c_psnr = uv_psnr(&oracle_nv12, &fast_nv12, dw as usize, dh as usize);
            assert!(
                psnr >= min_psnr && c_psnr >= min_psnr,
                "{label}: Y-PSNR {psnr:.2} dB / UV-PSNR {c_psnr:.2} dB < {min_psnr} dB (max_y={max_y}, max_uv={max_uv})"
            );

            // Planar YUV420P delivery must match NV12 delivery byte-for-byte after deinterleave.
            let mut fast_yuv = vec![0u8; oracle_nv12.len()];
            exec.render_delivery_into(
                frame,
                pose,
                (dw, dh),
                delivery_color,
                PixelFormat::Yuv420p,
                &mut fast_yuv,
            )
            .unwrap();
            let y_len = (dw * dh) as usize;
            let uv_len = y_len / 4;
            assert_eq!(
                fast_yuv[..y_len],
                fast_nv12[..y_len],
                "{label}: YUV420P Y mismatch"
            );
            for i in 0..uv_len {
                assert_eq!(
                    (fast_yuv[y_len + i], fast_yuv[y_len + uv_len + i]),
                    (fast_nv12[y_len + i * 2], fast_nv12[y_len + i * 2 + 1]),
                    "{label}: YUV420P UV mismatch at {i}"
                );
            }
        };

        let (cw, ch) = (320u32, 180u32);
        let lens = Lens::fisheye(cw, ch, 160.0, 160.0, 160.0, 90.0, [-0.02, 0.004, 0.0, 0.0]);
        let stereo_cal = Calibration::new(
            vec![lens.clone(), lens.clone()],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing {
                yaw: 0.05,
                tilt: 0.12,
                roll: -0.04,
            },
        );
        let f0 = make_textured_nv12(cw, ch, 0.0);
        let f1 = make_textured_nv12(cw, ch, 1.1);
        let nv12_stereo = FrameSet::Nv12(vec![f0.clone(), f1.clone()]);
        let yuv_stereo = FrameSet::Yuv420p(vec![
            Arc::new(Yuv420pData {
                size: (cw, ch),
                y: f0.y_plane().to_vec(),
                u: f0.uv_plane().iter().step_by(2).copied().collect(),
                v: f0.uv_plane().iter().skip(1).step_by(2).copied().collect(),
            }),
            Arc::new(Yuv420pData {
                size: (cw, ch),
                y: f1.y_plane().to_vec(),
                u: f1.uv_plane().iter().step_by(2).copied().collect(),
                v: f1.uv_plane().iter().skip(1).step_by(2).copied().collect(),
            }),
        ]);
        let p010_stereo = FrameSet::P010(vec![
            Arc::new(P010Data {
                size: (cw, ch),
                y: f0
                    .y_plane()
                    .iter()
                    .map(|&b| (u16::from(b) << 8) & 0xFFC0)
                    .collect(),
                uv: f0
                    .uv_plane()
                    .iter()
                    .map(|&b| (u16::from(b) << 8) & 0xFFC0)
                    .collect(),
            }),
            Arc::new(P010Data {
                size: (cw, ch),
                y: f1
                    .y_plane()
                    .iter()
                    .map(|&b| (u16::from(b) << 8) & 0xFFC0)
                    .collect(),
                uv: f1
                    .uv_plane()
                    .iter()
                    .map(|&b| (u16::from(b) << 8) & 0xFFC0)
                    .collect(),
            }),
        ]);
        let delivery = YuvColor::delivery(YuvMatrix::Bt709);

        // 1. Moving followcam poses (different pose every frame) + non-aligned viewport crop (323x181 -> 320x180).
        let mut exec = CpuExecutor::new(
            stereo_cal.clone(),
            ViewportSize {
                width: 323,
                height: 181,
            },
            vec![(cw, ch); 2],
            false,
        )
        .unwrap();
        for (idx, pose) in [
            RenderPose {
                yaw: -0.25,
                pitch: 0.04,
                fov_degrees: 55.0,
            },
            RenderPose {
                yaw: 0.0,
                pitch: -0.02,
                fov_degrees: 75.0,
            },
            RenderPose {
                yaw: 0.30,
                pitch: 0.08,
                fov_degrees: 45.0,
            },
            // Static repeat triggers compact static cache hit path.
            RenderPose {
                yaw: 0.30,
                pitch: 0.08,
                fov_degrees: 45.0,
            },
            RenderPose {
                yaw: 0.30,
                pitch: 0.08,
                fov_degrees: 45.0,
            },
        ]
        .into_iter()
        .enumerate()
        {
            check_case(
                &format!("stereo-nv12-pose-{idx}"),
                &mut exec,
                &nv12_stereo,
                pose,
                delivery,
                45.0,
            );
        }
        check_case(
            "stereo-yuv420p",
            &mut exec,
            &yuv_stereo,
            RenderPose {
                yaw: 0.05,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            delivery,
            45.0,
        );
        check_case(
            "stereo-p010-sdr",
            &mut exec,
            &p010_stereo,
            RenderPose {
                yaw: 0.05,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            delivery,
            45.0,
        );

        // 2. Static Panini / Equirectangular / Cylinder output charts.
        for (name, chart) in [
            ("panini-out", SphericalMap::Panini(Panini::default())),
            (
                "equirect-out",
                SphericalMap::Equirectangular(Equirectangular {
                    lon_min: -1.1,
                    lon_max: 1.1,
                    lat_min: -0.5,
                    lat_max: 0.5,
                }),
            ),
            (
                "cylinder-out",
                SphericalMap::Cylinder(Cylinder::symmetric_deg(140.0, 65.0)),
            ),
        ] {
            exec.set_output_chart_override(Some(chart)).unwrap();
            check_case(
                name,
                &mut exec,
                &nv12_stereo,
                RenderPose::default(),
                delivery,
                45.0,
            );
            // Second frame exercises static cache hit for panorama output.
            check_case(
                &format!("{name}-cached"),
                &mut exec,
                &nv12_stereo,
                RenderPose::default(),
                delivery,
                45.0,
            );
        }
        exec.set_output_chart_override(None).unwrap();

        // 3. Color presets (daylight/dramatic/vivid), full-range -> limited-range, color-match, HDR PQ tone-map.
        for preset in [
            ColorGradePreset::Daylight,
            ColorGradePreset::Dramatic,
            ColorGradePreset::Vivid,
        ] {
            exec.set_color_grade(preset.static_grade().unwrap())
                .unwrap();
            check_case(
                &format!("grade-{preset}"),
                &mut exec,
                &nv12_stereo,
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: 65.0,
                },
                delivery,
                45.0,
            );
        }
        exec.set_color_grade(ColorGrade::IDENTITY).unwrap();

        // BT.2020 SDR passthrough grading (verifies grading_luma_weights matches BT.2020).
        let bt2020_sdr = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            primaries: ColorPrimaries::Bt2020,
            transfer: ColorTransfer::Sdr,
            ..Default::default()
        };
        exec.set_source_color(bt2020_sdr);
        exec.set_color_grade(ColorGradePreset::Dramatic.static_grade().unwrap())
            .unwrap();
        check_case(
            "grade-bt2020-sdr-dramatic",
            &mut exec,
            &nv12_stereo,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            YuvColor::delivery(YuvMatrix::Bt2020Ncl),
            45.0,
        );
        exec.set_color_grade(ColorGrade::IDENTITY).unwrap();
        exec.set_source_color(YuvColor::default());

        // Adaptive color grading (ColorGradeMode::Auto) parity between fast delivery and oracle,
        // including cold-start gather directly through `render_delivery_into`.
        let mut auto_fast = CpuExecutor::new(
            stereo_cal.clone(),
            ViewportSize {
                width: 323,
                height: 181,
            },
            vec![(cw, ch); 2],
            false,
        )
        .unwrap();
        auto_fast
            .set_color_grade_mode(ColorGradeMode::Auto)
            .unwrap();
        let mut auto_buf = vec![0u8; (320 * 180 * 3) / 2];
        let auto_pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 65.0,
        };
        auto_fast
            .render_delivery_into(
                &nv12_stereo,
                auto_pose,
                (320, 180),
                delivery,
                PixelFormat::Nv12,
                &mut auto_buf,
            )
            .unwrap();
        exec.set_color_grade_mode(ColorGradeMode::Auto).unwrap();
        check_case(
            "grade-auto-mode",
            &mut exec,
            &nv12_stereo,
            auto_pose,
            delivery,
            45.0,
        );
        assert_eq!(
            auto_fast.color_grade(),
            exec.color_grade(),
            "cold-start fast delivery Auto grade must match oracle Auto grade bit-for-bit"
        );
        assert_ne!(
            exec.color_grade(),
            ColorGrade::IDENTITY,
            "Auto mode must produce a non-identity adapted grade on textured input"
        );
        auto_fast.reset_temporal_color();
        assert_eq!(auto_fast.color_grade(), ColorGrade::IDENTITY);
        exec.set_color_grade(ColorGrade::IDENTITY).unwrap();

        exec.set_source_color(YuvColor {
            full_range: true,
            ..Default::default()
        });
        check_case(
            "full-range-to-limited",
            &mut exec,
            &nv12_stereo,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            delivery,
            45.0,
        );

        exec.set_source_color(YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            primaries: ColorPrimaries::Bt2020,
            transfer: ColorTransfer::Pq,
            samples: YuvSampleFormat::P010,
            full_range: false,
        });
        exec.set_output_color_mode(OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390));
        exec.set_color_grade(ColorGradePreset::Daylight.static_grade().unwrap())
            .unwrap();
        check_case(
            "p010-pq-tonemap-daylight",
            &mut exec,
            &p010_stereo,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            delivery,
            45.0,
        );
        exec.set_output_color_mode(OutputColorMode::Passthrough);
        exec.set_color_grade(ColorGrade::IDENTITY).unwrap();
        exec.set_source_color(YuvColor::default());

        // Color-match auto (compare against same warm-started transforms on a fresh pair).
        exec.set_color_match_mode(ColorMatchMode::Auto);
        check_case(
            "color-match-auto",
            &mut exec,
            &nv12_stereo,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            delivery,
            45.0,
        );
        exec.set_color_match_mode(ColorMatchMode::Off);

        // 4. 3-cam and 4-cam rigs + 90/180/270 rotations + stacked tiled layout + mono 360 wrap.
        let rig3 = CameraRig {
            cameras: [-0.6, 0.0, 0.6]
                .map(|y| RigCamera {
                    rotation: [0.0, y, 0.0],
                    ..Default::default()
                })
                .into(),
            blend_width_rad: 0.05,
        };
        let cal3 = Calibration::new(vec![lens.clone(); 3], rig3, Framing::default());
        let f2 = make_textured_nv12(cw, ch, 2.2);
        let mut exec3 = CpuExecutor::new(
            cal3,
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(cw, ch); 3],
            false,
        )
        .unwrap();
        check_case(
            "rig-3cam",
            &mut exec3,
            &FrameSet::Nv12(vec![f0.clone(), f1.clone(), f2.clone()]),
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 70.0,
            },
            delivery,
            45.0,
        );

        // Rotations 90 / 180 / 270 on mono Cylinder.
        let mono_cal = Calibration::new(
            vec![Lens::flat(cw, ch)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        for rot in [0, 90, 180, 270] {
            let mut mexec = CpuExecutor::new(
                mono_cal.clone(),
                ViewportSize {
                    width: 256,
                    height: 144,
                },
                vec![(cw, ch)],
                false,
            )
            .unwrap();
            mexec.set_camera_rotations(&[rot]).unwrap();
            check_case(
                &format!("mono-rot-{rot}"),
                &mut mexec,
                &FrameSet::Nv12(vec![f0.clone()]),
                RenderPose {
                    yaw: 0.1,
                    pitch: -0.05,
                    fov_degrees: 60.0,
                },
                delivery,
                45.0,
            );
        }

        // Stacked tiled stereo layout.
        let stacked_layout = StreamLayout::stacked_grid(cw, ch, 2, 1, 2).unwrap();
        let mut sy = Vec::with_capacity((cw * ch * 2) as usize);
        sy.extend_from_slice(f0.y_plane());
        sy.extend_from_slice(f1.y_plane());
        let mut suv = Vec::with_capacity((cw * ch) as usize);
        suv.extend_from_slice(f0.uv_plane());
        suv.extend_from_slice(f1.uv_plane());
        let stacked_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((cw, ch * 2), sy, suv).unwrap(),
        )]);
        let mut sexec = CpuExecutor::new(
            stereo_cal,
            ViewportSize {
                width: 256,
                height: 144,
            },
            stacked_layout,
            false,
        )
        .unwrap();
        check_case(
            "stacked-tiled-stereo",
            &mut sexec,
            &stacked_frame,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            delivery,
            45.0,
        );

        // Mono 360° antimeridian wrap.
        let eq_cal = Calibration::new(
            vec![Lens::flat(cw, ch)],
            Equirectangular::full_360(),
            Framing::default(),
        );
        let mut eq_exec = CpuExecutor::new(
            eq_cal,
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        check_case(
            "mono-equirect-360-wrap",
            &mut eq_exec,
            &FrameSet::Nv12(vec![f0]),
            RenderPose {
                yaw: std::f32::consts::PI,
                pitch: 0.0,
                fov_degrees: 80.0,
            },
            delivery,
            45.0,
        );
    }

    #[test]
    fn fast_delivery_edge_cases_match_oracle() {
        use crate::projection::{CameraRig, Cylinder, Equirectangular};
        use crate::render::color::YuvMatrix;
        use crate::render::nv12_cpu::{nv12_dims, rgba_to_nv12_with_color_into};
        use crate::source::{CameraBinding, Nv12Data, TileRect};
        use std::sync::Arc;

        let delivery = YuvColor::delivery(YuvMatrix::Bt709);
        let assert_oracle_psnr = |label: &str,
                                  exec: &mut CpuExecutor,
                                  frame: &FrameSet,
                                  pose: RenderPose,
                                  min_psnr: f64|
         -> (Vec<u8>, Vec<u8>) {
            let (ow, oh) = exec.output_dims();
            let (dw, dh) = nv12_dims(ow, oh);
            let FrameSet::Nv12(cams) = frame else {
                unreachable!()
            };
            let p: Vec<_> = cams.iter().map(|c| c.as_planes()).collect();
            let oracle_rgba = exec.stitch_nv12(&p, pose).unwrap();
            let mut oracle_nv12 = Vec::new();
            rgba_to_nv12_with_color_into(&oracle_rgba, ow, dw, dh, delivery, &mut oracle_nv12)
                .unwrap();
            let mut fast_nv12 = vec![0u8; oracle_nv12.len()];
            exec.render_delivery_into(
                frame,
                pose,
                (dw, dh),
                delivery,
                PixelFormat::Nv12,
                &mut fast_nv12,
            )
            .unwrap();
            let (psnr, max_y, max_uv) =
                y_psnr_and_max_diffs(&oracle_nv12, &fast_nv12, dw as usize, dh as usize);
            let c_psnr = uv_psnr(&oracle_nv12, &fast_nv12, dw as usize, dh as usize);
            assert!(
                psnr >= min_psnr && c_psnr >= min_psnr,
                "{label}: Y-PSNR {psnr:.2} dB / UV-PSNR {c_psnr:.2} dB < {min_psnr} dB (max_y={max_y}, max_uv={max_uv})"
            );
            (oracle_nv12, fast_nv12)
        };

        // 1. Narrow 320x2 tile and 1-pixel content column at x=319 must never panic.
        let (sw, sh) = (320u32, 360u32);
        let y_grad: Vec<u8> = (0..(sw * sh) as usize)
            .map(|i| 32 + ((i * 7) % 180) as u8)
            .collect();
        let uv_mid = vec![128u8; (sw * (sh / 2)) as usize];
        let stream_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((sw, sh), y_grad, uv_mid).unwrap(),
        )]);
        let mono_cyl_cal = Calibration::new(
            vec![Lens::flat(sw, sh)],
            Cylinder::symmetric_deg(120.0, 60.0),
            Framing::default(),
        );
        for (name, rect) in [
            ("narrow-320x2-tile", TileRect::new(0, 12, 320, 2)),
            (
                "one-px-col-x319",
                TileRect {
                    tile: [0, 0, 320, 360],
                    content: [319, 0, 1, 360],
                },
            ),
        ] {
            let layout = StreamLayout {
                stream_sizes: vec![(sw, sh)],
                cameras: vec![CameraBinding {
                    stream: 0,
                    rect: Some(rect),
                }],
            };
            let mut exec = CpuExecutor::new(
                mono_cyl_cal.clone(),
                ViewportSize {
                    width: 128,
                    height: 64,
                },
                layout,
                false,
            )
            .unwrap();
            assert_oracle_psnr(
                name,
                &mut exec,
                &stream_frame,
                RenderPose {
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_degrees: 50.0,
                },
                45.0,
            );
        }

        // 2. Opposing out-of-gamut BT.709 cameras across stereo seam must clip before blending.
        let (cw, ch) = (320u32, 180u32);
        let lens = Lens::fisheye(cw, ch, 160.0, 160.0, 160.0, 90.0, [0.0; 4]);
        let stereo_cal = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.08),
            Framing::default(),
        );
        let make_solid_nv12 = |w: u32, h: u32, yv: u8, cb: u8, cr: u8| {
            let mut uv = vec![0u8; (w * (h / 2)) as usize];
            for px in uv.chunks_exact_mut(2) {
                px[0] = cb;
                px[1] = cr;
            }
            Arc::new(Nv12Data::new((w, h), vec![yv; (w * h) as usize], uv).unwrap())
        };
        let mut stereo_exec = CpuExecutor::new(
            stereo_cal,
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(cw, ch); 2],
            false,
        )
        .unwrap();
        let seam_oog = FrameSet::Nv12(vec![
            make_solid_nv12(cw, ch, 16, 128, 240),
            make_solid_nv12(cw, ch, 16, 128, 16),
        ]);
        assert_oracle_psnr(
            "seam-opposing-out-of-gamut",
            &mut stereo_exec,
            &seam_oog,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            45.0,
        );

        // 3. Single-camera alternating extreme Cr (16 / 240) with low Y=40 triggers RGB gamut clip.
        let mut alt_uv = vec![128u8; (cw * (ch / 2)) as usize];
        for r in 0..(ch / 2) as usize {
            for c in 0..(cw / 2) as usize {
                let idx = r * cw as usize + c * 2;
                alt_uv[idx] = 128;
                alt_uv[idx + 1] = if (r + c) % 2 == 0 { 16 } else { 240 };
            }
        }
        let alt_yuv_frame = FrameSet::Yuv420p(vec![Arc::new(crate::source::Yuv420pData {
            size: (cw, ch),
            y: vec![40u8; (cw * ch) as usize],
            u: alt_uv.iter().step_by(2).copied().collect(),
            v: alt_uv.iter().skip(1).step_by(2).copied().collect(),
        })]);
        let alt_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((cw, ch), vec![40u8; (cw * ch) as usize], alt_uv).unwrap(),
        )]);
        let mut alt_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Cylinder::symmetric_deg(120.0, 60.0),
                Framing::default(),
            ),
            ViewportSize {
                width: 160,
                height: 96,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        for (tag, frame_ref, fov) in [
            ("single-alt-cr-1tap-nv12", &alt_frame, 45.0),
            ("single-alt-cr-rgss-nv12", &alt_frame, 100.0),
            ("single-alt-cr-1tap-yuv420p", &alt_yuv_frame, 45.0),
        ] {
            let (ow, oh) = alt_exec.output_dims();
            let (dw, dh) = nv12_dims(ow, oh);
            let pose = RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: fov,
            };
            let oracle_rgba = match frame_ref {
                FrameSet::Nv12(cams) => {
                    let p: Vec<_> = cams.iter().map(|c| c.as_planes()).collect();
                    alt_exec.stitch_nv12(&p, pose).unwrap()
                }
                FrameSet::Yuv420p(cams) => {
                    let p: Vec<_> = cams.iter().map(|c| c.as_planes()).collect();
                    alt_exec.stitch_yuv(&p, pose).unwrap()
                }
                _ => unreachable!(),
            };
            let mut oracle_nv12 = Vec::new();
            rgba_to_nv12_with_color_into(&oracle_rgba, ow, dw, dh, delivery, &mut oracle_nv12)
                .unwrap();
            let mut fast_nv12 = vec![0u8; oracle_nv12.len()];
            alt_exec
                .render_delivery_into(
                    frame_ref,
                    pose,
                    (dw, dh),
                    delivery,
                    PixelFormat::Nv12,
                    &mut fast_nv12,
                )
                .unwrap();
            let (psnr, max_y, max_uv) =
                y_psnr_and_max_diffs(&oracle_nv12, &fast_nv12, dw as usize, dh as usize);
            let c_psnr = uv_psnr(&oracle_nv12, &fast_nv12, dw as usize, dh as usize);
            assert!(
                psnr >= 45.0 && c_psnr >= 45.0,
                "{tag}: Y-PSNR {psnr:.2} dB / UV-PSNR {c_psnr:.2} dB < 45 dB (max_y={max_y}, max_uv={max_uv})"
            );
        }

        // 4. 360° mono RGSS antimeridian tap wrapping at yaw=3.1155, VFOV=150°.
        let mut bw_y = vec![16u8; (cw * ch) as usize];
        for r in 0..ch as usize {
            for c in 0..(cw / 2) as usize {
                bw_y[r * cw as usize + c] = 235;
            }
        }
        let bw_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((cw, ch), bw_y, vec![128u8; (cw * (ch / 2)) as usize]).unwrap(),
        )]);
        let mut eq360_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Equirectangular::full_360(),
                Framing::default(),
            ),
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        assert_oracle_psnr(
            "mono-360-rgss-antimeridian",
            &mut eq360_exec,
            &bw_frame,
            RenderPose {
                yaw: 3.1155,
                pitch: 0.0,
                fov_degrees: 150.0,
            },
            45.0,
        );

        // 5. High-vertical-curvature Cylinder(v=±4) -> Equirectangular(lat=±1.5) horizontal edge.
        let mut h_edge_y = vec![20u8; (cw * ch) as usize];
        for r in 0..(ch / 2) as usize {
            h_edge_y[r * cw as usize..(r + 1) * cw as usize].fill(230);
        }
        let h_edge_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((cw, ch), h_edge_y, vec![128u8; (cw * (ch / 2)) as usize]).unwrap(),
        )]);
        let mut curv_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Cylinder {
                    lon_min: -std::f64::consts::FRAC_PI_2,
                    lon_max: std::f64::consts::FRAC_PI_2,
                    v_min: -4.0,
                    v_max: 4.0,
                },
                Framing::default(),
            ),
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        curv_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: -std::f64::consts::FRAC_PI_2,
                lon_max: std::f64::consts::FRAC_PI_2,
                lat_min: -1.5,
                lat_max: 1.5,
            })))
            .unwrap();
        assert_oracle_psnr(
            "cylinder-to-equirect-vertical-curvature",
            &mut curv_exec,
            &h_edge_frame,
            RenderPose::default(),
            45.0,
        );

        // 6. Narrow mono equirectangular band [0.012, 0.023] rad between tile knots must not be erased.
        let bright_frame = FrameSet::Nv12(vec![make_solid_nv12(cw, ch, 235, 128, 128)]);
        let mut narrow_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Equirectangular {
                    lon_min: 0.012,
                    lon_max: 0.023,
                    lat_min: -0.5,
                    lat_max: 0.5,
                },
                Framing::default(),
            ),
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        assert_oracle_psnr(
            "mono-narrow-band-not-erased",
            &mut narrow_exec,
            &bright_frame,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 60.0,
            },
            45.0,
        );

        // 7. Sharp in-gamut Cb step (79 -> 177) at a 16-px tile boundary must match oracle chroma.
        let (tw, th) = (128u32, 64u32);
        let mut step_uv = vec![128u8; (tw * (th / 2)) as usize];
        for r in 0..(th / 2) as usize {
            for c in 0..(tw / 2) as usize {
                // Place Cb step right at x = 32 (c = 16, exact 16-px tile boundary).
                let idx = r * tw as usize + c * 2;
                step_uv[idx] = if c < 16 { 79 } else { 177 };
                step_uv[idx + 1] = 128;
            }
        }
        let step_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((tw, th), vec![128u8; (tw * th) as usize], step_uv).unwrap(),
        )]);
        let eq_1to1 = Equirectangular {
            lon_min: -0.5,
            lon_max: 0.5,
            lat_min: -0.25,
            lat_max: 0.25,
        };
        let mut edge_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(tw, th)], eq_1to1, Framing::default()),
            ViewportSize {
                width: tw,
                height: th,
            },
            vec![(tw, th)],
            false,
        )
        .unwrap();
        edge_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(eq_1to1)))
            .unwrap();
        let (oracle_nv12, fast_nv12) = assert_oracle_psnr(
            "sharp-cb-step-at-tile-edge",
            &mut edge_exec,
            &step_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, _, max_uv) =
            y_psnr_and_max_diffs(&oracle_nv12, &fast_nv12, tw as usize, th as usize);
        assert!(
            max_uv <= 1,
            "tile-edge Cb step diverged from oracle (max_uv={max_uv})"
        );
    }

    #[test]
    fn fast_delivery_precision_and_seam_edge_cases_match_oracle() {
        use crate::projection::{CameraRig, Cylinder, Equirectangular};
        use crate::render::color::YuvMatrix;
        use crate::render::nv12_cpu::{nv12_dims, rgba_to_nv12_with_color_into};
        use crate::source::{CameraBinding, Nv12Data, TileRect};
        use std::sync::Arc;

        let delivery = YuvColor::delivery(YuvMatrix::Bt709);
        let check_nv12 = |label: &str,
                          exec: &mut CpuExecutor,
                          frame: &FrameSet,
                          pose: RenderPose,
                          min_psnr: f64|
         -> (Vec<u8>, Vec<u8>) {
            let (ow, oh) = exec.output_dims();
            let (dw, dh) = nv12_dims(ow, oh);
            let FrameSet::Nv12(cams) = frame else {
                unreachable!()
            };
            let p: Vec<_> = cams.iter().map(|c| c.as_planes()).collect();
            let oracle_rgba = exec.stitch_nv12(&p, pose).unwrap();
            let mut oracle_nv12 = Vec::new();
            rgba_to_nv12_with_color_into(&oracle_rgba, ow, dw, dh, delivery, &mut oracle_nv12)
                .unwrap();
            let mut fast_nv12 = vec![0u8; oracle_nv12.len()];
            exec.render_delivery_into(
                frame,
                pose,
                (dw, dh),
                delivery,
                PixelFormat::Nv12,
                &mut fast_nv12,
            )
            .unwrap();
            let (psnr, max_y, max_uv) =
                y_psnr_and_max_diffs(&oracle_nv12, &fast_nv12, dw as usize, dh as usize);
            let c_psnr = uv_psnr(&oracle_nv12, &fast_nv12, dw as usize, dh as usize);
            assert!(
                psnr >= min_psnr && c_psnr >= min_psnr,
                "{label}: Y-PSNR {psnr:.2} dB / UV-PSNR {c_psnr:.2} dB < {min_psnr} dB (max_y={max_y}, max_uv={max_uv})"
            );
            (oracle_nv12, fast_nv12)
        };

        // 1. Tiled 360° mono antimeridian RGSS (316x180 tile inside 320x180 stream).
        let (cw, ch) = (320u32, 180u32);
        let mut bw_y = vec![16u8; (cw * ch) as usize];
        for r in 0..ch as usize {
            for c in 0..(cw / 2) as usize {
                bw_y[r * cw as usize + c] = 235;
            }
        }
        let bw_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((cw, ch), bw_y, vec![128u8; (cw * (ch / 2)) as usize]).unwrap(),
        )]);
        let tiled_360_layout = StreamLayout {
            stream_sizes: vec![(cw, ch)],
            cameras: vec![CameraBinding {
                stream: 0,
                rect: Some(TileRect::new(2, 0, 316, 180)),
            }],
        };
        let mut tiled_360_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Equirectangular::full_360(),
                Framing::default(),
            ),
            ViewportSize {
                width: 256,
                height: 144,
            },
            tiled_360_layout,
            false,
        )
        .unwrap();
        check_nv12(
            "tiled-360-antimeridian-rgss",
            &mut tiled_360_exec,
            &bw_frame,
            RenderPose {
                yaw: 3.1155,
                pitch: 0.0,
                fov_degrees: 150.0,
            },
            45.0,
        );

        // 2. RGSS per-tap gamut clipping: Y=[16,16,160,160], Cb=128, Cr=170 (128x64 -> 32x16).
        let (tw, th) = (128u32, 64u32);
        let y_pat = [16u8, 16, 160, 160];
        let mut rgss_y = vec![0u8; (tw * th) as usize];
        for r in 0..th as usize {
            for c in 0..tw as usize {
                rgss_y[r * tw as usize + c] = y_pat[c % 4];
            }
        }
        let mut rgss_uv = vec![0u8; (tw * (th / 2)) as usize];
        for px in rgss_uv.chunks_exact_mut(2) {
            px[0] = 128;
            px[1] = 170;
        }
        let rgss_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((tw, th), rgss_y, rgss_uv).unwrap(),
        )]);
        let eq_box = Equirectangular {
            lon_min: -0.5,
            lon_max: 0.5,
            lat_min: -0.25,
            lat_max: 0.25,
        };
        let mut rgss_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(tw, th)], eq_box, Framing::default()),
            ViewportSize {
                width: 32,
                height: 16,
            },
            vec![(tw, th)],
            false,
        )
        .unwrap();
        rgss_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(eq_box)))
            .unwrap();
        check_nv12(
            "rgss-per-tap-gamut-clip",
            &mut rgss_exec,
            &rgss_frame,
            RenderPose::default(),
            45.0,
        );

        // 3a. Vertical chroma row excursion (Cr=240 every 3rd chroma row, Y=16).
        let mut v_oog_uv = vec![128u8; (tw * (th / 2)) as usize];
        for r in 0..(th / 2) as usize {
            let cr = if r % 3 == 0 { 240 } else { 128 };
            for c in 0..(tw / 2) as usize {
                v_oog_uv[r * tw as usize + c * 2] = 128;
                v_oog_uv[r * tw as usize + c * 2 + 1] = cr;
            }
        }
        let v_oog_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((tw, th), vec![16u8; (tw * th) as usize], v_oog_uv).unwrap(),
        )]);
        let mut eq1to1_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(tw, th)], eq_box, Framing::default()),
            ViewportSize {
                width: tw,
                height: th,
            },
            vec![(tw, th)],
            false,
        )
        .unwrap();
        eq1to1_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(eq_box)))
            .unwrap();
        check_nv12(
            "vertical-chroma-row-excursion",
            &mut eq1to1_exec,
            &v_oog_frame,
            RenderPose::default(),
            45.0,
        );

        // 3b. Vertical alternating in-gamut Cb rows (79 / 177) must match oracle chroma.
        let mut v_alt_uv = vec![128u8; (tw * (th / 2)) as usize];
        for r in 0..(th / 2) as usize {
            let cb = if r % 2 == 0 { 79 } else { 177 };
            for c in 0..(tw / 2) as usize {
                v_alt_uv[r * tw as usize + c * 2] = cb;
                v_alt_uv[r * tw as usize + c * 2 + 1] = 128;
            }
        }
        let v_alt_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((tw, th), vec![128u8; (tw * th) as usize], v_alt_uv).unwrap(),
        )]);
        let (o_valt, f_valt) = check_nv12(
            "vertical-alternating-cb-rows",
            &mut eq1to1_exec,
            &v_alt_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, _, max_uv) = y_psnr_and_max_diffs(&o_valt, &f_valt, tw as usize, th as usize);
        assert!(
            max_uv <= 1,
            "vertical alternating Cb rows diverged from oracle (max_uv={max_uv})"
        );

        // 4. Valid half-texel border RGSS taps on 100° cylinder with Y=[128,224,128,32].
        let cy_pat = [128u8, 224, 128, 32];
        let mut cyl_y = vec![0u8; (cw * ch) as usize];
        for r in 0..ch as usize {
            for c in 0..cw as usize {
                cyl_y[r * cw as usize + c] = cy_pat[c % 4];
            }
        }
        let cyl_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((cw, ch), cyl_y, vec![128u8; (cw * (ch / 2)) as usize]).unwrap(),
        )]);
        let mut cyl_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Cylinder::symmetric_deg(120.0, 60.0),
                Framing::default(),
            ),
            ViewportSize {
                width: 160,
                height: 96,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        check_nv12(
            "half-texel-rgss-border-taps",
            &mut cyl_exec,
            &cyl_frame,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 100.0,
            },
            45.0,
        );

        // 5. Narrow-angle stereo seam near camera optical axes (`dual_yaw(0.03, 0.02)`).
        let lens = Lens::fisheye(cw, ch, 160.0, 160.0, 160.0, 90.0, [0.0; 4]);
        let narrow_rig_cal = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(0.03, 0.02),
            Framing::default(),
        );
        let mut narrow_rig_exec = CpuExecutor::new(
            narrow_rig_cal,
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(cw, ch); 2],
            false,
        )
        .unwrap();
        let bw_stereo = FrameSet::Nv12(vec![
            Arc::new(
                Nv12Data::new(
                    (cw, ch),
                    vec![16u8; (cw * ch) as usize],
                    vec![128u8; (cw * (ch / 2)) as usize],
                )
                .unwrap(),
            ),
            Arc::new(
                Nv12Data::new(
                    (cw, ch),
                    vec![235u8; (cw * ch) as usize],
                    vec![128u8; (cw * (ch / 2)) as usize],
                )
                .unwrap(),
            ),
        ]);
        check_nv12(
            "narrow-stereo-seam-near-axis",
            &mut narrow_rig_exec,
            &bw_stereo,
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            45.0,
        );

        // 6. Half-pixel offset Y=16/17 under high-gain grading (no early integer rounding).
        let mut alt_y1617 = vec![0u8; (tw * th) as usize];
        for r in 0..th as usize {
            for c in 0..tw as usize {
                alt_y1617[r * tw as usize + c] = if c % 2 == 0 { 16 } else { 17 };
            }
        }
        let y1617_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((tw, th), alt_y1617, vec![128u8; (tw * (th / 2)) as usize]).unwrap(),
        )]);
        let half_px_lon = 0.5 * (eq_box.lon_max - eq_box.lon_min) / f64::from(tw);
        let mut grade_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(tw, th)], eq_box, Framing::default()),
            ViewportSize {
                width: tw,
                height: th,
            },
            vec![(tw, th)],
            false,
        )
        .unwrap();
        grade_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: eq_box.lon_min + half_px_lon,
                lon_max: eq_box.lon_max + half_px_lon,
                lat_min: eq_box.lat_min,
                lat_max: eq_box.lat_max,
            })))
            .unwrap();
        grade_exec
            .set_color_grade(ColorGrade {
                exposure_ev: 2.0,
                contrast: -0.5,
                shadows: 1.0,
                ..ColorGrade::IDENTITY
            })
            .unwrap();
        check_nv12(
            "grading-half-pixel-subcode-precision",
            &mut grade_exec,
            &y1617_frame,
            RenderPose::default(),
            45.0,
        );

        // 7. Tile-boundary-invariant chroma filtering on repeating Cb=[84,176,124,160].
        let cb_seq = [84u8, 176, 124, 160];
        let mut out_at_col = Vec::new();
        for start_c in [14usize, 25usize] {
            let mut pat_uv = vec![128u8; (tw * (th / 2)) as usize];
            for r in 0..(th / 2) as usize {
                for c in 0..(tw / 2) as usize {
                    let cb = if c >= start_c && c < start_c + 16 {
                        cb_seq[(c - start_c) % 4]
                    } else {
                        128
                    };
                    pat_uv[r * tw as usize + c * 2] = cb;
                    pat_uv[r * tw as usize + c * 2 + 1] = 128;
                }
            }
            let pat_frame = FrameSet::Nv12(vec![Arc::new(
                Nv12Data::new((tw, th), vec![128u8; (tw * th) as usize], pat_uv).unwrap(),
            )]);
            let (o_pat, f_pat) = check_nv12(
                &format!("tile-invariant-cb-start-{start_c}"),
                &mut eq1to1_exec,
                &pat_frame,
                RenderPose::default(),
                45.0,
            );
            let y_len = (tw * th) as usize;
            let row_mid = (th as usize / 4) * tw as usize;
            let sample_c = start_c + 5;
            let o_cb = o_pat[y_len + row_mid + sample_c * 2];
            let f_cb = f_pat[y_len + row_mid + sample_c * 2];
            assert!(
                o_cb.abs_diff(f_cb) <= 1,
                "start_c={start_c}: Cb mismatch oracle={o_cb} fast={f_cb}"
            );
            out_at_col.push(f_cb);
        }
        assert_eq!(
            out_at_col[0], out_at_col[1],
            "tile alignment changed chroma output: {:?}",
            out_at_col
        );

        // 8. Full-width vertically-tiled 360° input must preserve outermost columns without horizontal inset.
        let mut fw_y = vec![16u8; 128 * 128];
        for r in 0..64 {
            fw_y[r * 128] = 235;
            fw_y[r * 128 + 127] = 235;
        }
        let fw_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((128, 128), fw_y, vec![128u8; 128 * 64]).unwrap(),
        )]);
        let fw_layout = StreamLayout {
            stream_sizes: vec![(128, 128)],
            cameras: vec![CameraBinding {
                stream: 0,
                rect: Some(TileRect::new(0, 0, 128, 64)),
            }],
        };
        let eq_full = Equirectangular::full_360();
        let mut fw_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(128, 64)], eq_full, Framing::default()),
            ViewportSize {
                width: 128,
                height: 64,
            },
            fw_layout,
            false,
        )
        .unwrap();
        fw_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(eq_full)))
            .unwrap();
        check_nv12(
            "full-width-tiled-360-edges",
            &mut fw_exec,
            &fw_frame,
            RenderPose::default(),
            45.0,
        );

        // 9a. High-minification RGSS odd-column chroma excursion (640x320 -> 128x64, Cr=240 on chroma_x%5==3).
        let (hw, hh) = (640u32, 320u32);
        let mut odd_uv = vec![128u8; (hw * (hh / 2)) as usize];
        for r in 0..(hh / 2) as usize {
            for c in 0..(hw / 2) as usize {
                odd_uv[r * hw as usize + c * 2] = 128;
                odd_uv[r * hw as usize + c * 2 + 1] = if c % 5 == 3 { 240 } else { 128 };
            }
        }
        let odd_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((hw, hh), vec![16u8; (hw * hh) as usize], odd_uv).unwrap(),
        )]);
        let mut odd_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(hw, hh)], eq_box, Framing::default()),
            ViewportSize {
                width: 128,
                height: 64,
            },
            vec![(hw, hh)],
            false,
        )
        .unwrap();
        odd_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(eq_box)))
            .unwrap();
        check_nv12(
            "rgss-odd-col-chroma-excursion",
            &mut odd_exec,
            &odd_frame,
            RenderPose::default(),
            45.0,
        );

        // 9b. 2x RGSS alternating Cb=80/176 (256x128 -> 128x64) must match oracle chroma.
        let (w2, h2) = (256u32, 128u32);
        let mut alt2_uv = vec![128u8; (w2 * (h2 / 2)) as usize];
        for r in 0..(h2 / 2) as usize {
            for c in 0..(w2 / 2) as usize {
                alt2_uv[r * w2 as usize + c * 2] = if c % 2 == 0 { 80 } else { 176 };
                alt2_uv[r * w2 as usize + c * 2 + 1] = 128;
            }
        }
        let alt2_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((w2, h2), vec![128u8; (w2 * h2) as usize], alt2_uv).unwrap(),
        )]);
        let mut alt2_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(w2, h2)], eq_box, Framing::default()),
            ViewportSize {
                width: 128,
                height: 64,
            },
            vec![(w2, h2)],
            false,
        )
        .unwrap();
        alt2_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(eq_box)))
            .unwrap();
        let (o_alt2, f_alt2) = check_nv12(
            "rgss-2x-alternating-cb",
            &mut alt2_exec,
            &alt2_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, _, max_uv) = y_psnr_and_max_diffs(&o_alt2, &f_alt2, 128, 64);
        assert!(
            max_uv <= 1,
            "2x RGSS alternating Cb diverged from oracle (max_uv={max_uv})"
        );

        // 10. Seam per-pixel RGSS Jacobian on wide-FOV stereo rig (`dual_yaw(0.03, 0.2)`, 90° FOV).
        let (sw7, sh7) = (768u32, 480u32);
        let lens7 = Lens::fisheye(sw7, sh7, 250.0, 250.0, 384.0, 240.0, [0.0; 4]);
        let seam_rgss_cal = Calibration::new(
            vec![lens7.clone(), lens7],
            CameraRig::dual_yaw(0.03, 0.2),
            Framing::default(),
        );
        let pat7 = [32u8, 32, 224, 224];
        let mut y7 = vec![0u8; (sw7 * sh7) as usize];
        for r in 0..sh7 as usize {
            for c in 0..sw7 as usize {
                y7[r * sw7 as usize + c] = pat7[c % 4];
            }
        }
        let cam7 = Arc::new(
            Nv12Data::new((sw7, sh7), y7, vec![128u8; (sw7 * (sh7 / 2)) as usize]).unwrap(),
        );
        let mut seam_rgss_exec = CpuExecutor::new(
            seam_rgss_cal,
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(sw7, sh7); 2],
            false,
        )
        .unwrap();
        check_nv12(
            "seam-per-pixel-rgss-jacobian",
            &mut seam_rgss_exec,
            &FrameSet::Nv12(vec![cam7.clone(), cam7.clone()]),
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 90.0,
            },
            45.0,
        );

        // 11. Narrow biased seam (`dual_yaw(0.03, 0.0003)`, cam1 bias 0.027).
        let mut biased_rig = CameraRig::dual_yaw(0.03, 0.0003);
        biased_rig.cameras[1].seam_bias_rad = 0.027;
        let lens_b = Lens::fisheye(cw, ch, 160.0, 160.0, 160.0, 90.0, [0.0; 4]);
        let mut biased_exec = CpuExecutor::new(
            Calibration::new(vec![lens_b.clone(), lens_b], biased_rig, Framing::default()),
            ViewportSize {
                width: 128,
                height: 72,
            },
            vec![(cw, ch); 2],
            false,
        )
        .unwrap();
        check_nv12(
            "narrow-biased-seam-tolerance",
            &mut biased_exec,
            &bw_stereo,
            RenderPose {
                yaw: 0.0025,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            45.0,
        );

        // 12. BT.2020 PQ P010 passthrough grading near gamut clip boundary.
        let pq_p010 = YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            primaries: crate::render::color::ColorPrimaries::Bt2020,
            transfer: crate::render::color::ColorTransfer::Pq,
            samples: crate::render::color::YuvSampleFormat::P010,
            full_range: false,
        };
        let pq_grade = ColorGrade {
            exposure_ev: 2.0,
            contrast: 0.5,
            shadows: -1.0,
            highlights: 1.0,
            saturation: 1.0,
            vibrance: 1.0,
            ..ColorGrade::IDENTITY
        };
        let mut pq_uv = vec![0u16; (tw * (th / 2)) as usize];
        for px in pq_uv.chunks_exact_mut(2) {
            px[0] = 716u16 << 6;
            px[1] = 384u16 << 6;
        }
        let pq_frame = FrameSet::P010(vec![Arc::new(crate::source::P010Data {
            size: (tw, th),
            y: vec![328u16 << 6; (tw * th) as usize],
            uv: pq_uv,
        })]);
        let mut pq_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(tw, th)], eq_box, Framing::default()),
            ViewportSize {
                width: tw,
                height: th,
            },
            vec![(tw, th)],
            false,
        )
        .unwrap();
        pq_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(eq_box)))
            .unwrap();
        pq_exec.set_source_color(pq_p010);
        pq_exec.set_color_grade(pq_grade).unwrap();
        let pq_delivery = YuvColor::delivery(YuvMatrix::Bt2020Ncl);
        let FrameSet::P010(ref p010_cams) = pq_frame else {
            unreachable!()
        };
        let p010_planes: Vec<_> = p010_cams.iter().map(|c| c.as_planes()).collect();
        let o_pq_rgba = pq_exec
            .stitch_p010(&p010_planes, RenderPose::default())
            .unwrap();
        let mut o_pq_nv12 = Vec::new();
        rgba_to_nv12_with_color_into(&o_pq_rgba, tw, tw, th, pq_delivery, &mut o_pq_nv12).unwrap();
        let mut f_pq_nv12 = vec![0u8; o_pq_nv12.len()];
        pq_exec
            .render_delivery_into(
                &pq_frame,
                RenderPose::default(),
                (tw, th),
                pq_delivery,
                PixelFormat::Nv12,
                &mut f_pq_nv12,
            )
            .unwrap();
        let (pq_psnr, pq_max_y, pq_max_uv) =
            y_psnr_and_max_diffs(&o_pq_nv12, &f_pq_nv12, tw as usize, th as usize);
        let pq_uv_psnr = uv_psnr(&o_pq_nv12, &f_pq_nv12, tw as usize, th as usize);
        assert!(
            pq_psnr >= 45.0 && pq_uv_psnr >= 45.0,
            "pq-p010-passthrough-grade: Y-PSNR {pq_psnr:.2} dB / UV-PSNR {pq_uv_psnr:.2} dB < 45 dB (max_y={pq_max_y}, max_uv={pq_max_uv})"
        );

        // 13. RGSS tile-edge left-halo luma extrema (512x256 -> 128x64, Y=16 stripe at col 31 vs 33).
        let (w4, h4) = (512u32, 256u32);
        let mut halo_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(w4, h4)], eq_box, Framing::default()),
            ViewportSize {
                width: 128,
                height: 64,
            },
            vec![(w4, h4)],
            false,
        )
        .unwrap();
        halo_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(eq_box)))
            .unwrap();
        let mut halo_uv_base = vec![0u8; (w4 * (h4 / 2)) as usize];
        for px in halo_uv_base.chunks_exact_mut(2) {
            px[0] = 75;
            px[1] = 65;
        }
        let mut uv_pairs = Vec::new();
        for stripe_out_col in [31usize, 33usize] {
            let mut y4 = vec![128u8; (w4 * h4) as usize];
            let src_start = stripe_out_col * 4;
            for r in 0..h4 as usize {
                for dx in 0..4 {
                    y4[r * w4 as usize + src_start + dx] = 16;
                }
            }
            let h_frame = FrameSet::Nv12(vec![Arc::new(
                Nv12Data::new((w4, h4), y4, halo_uv_base.clone()).unwrap(),
            )]);
            let (o_h, f_h) = check_nv12(
                &format!("rgss-left-halo-col-{stripe_out_col}"),
                &mut halo_exec,
                &h_frame,
                RenderPose::default(),
                45.0,
            );
            let check_col = stripe_out_col.div_ceil(2);
            let off = 128 * 64 + 16 * 128 + check_col * 2;
            let o_uv = (o_h[off], o_h[off + 1]);
            let f_uv = (f_h[off], f_h[off + 1]);
            assert!(
                o_uv.0.abs_diff(f_uv.0) <= 1 && o_uv.1.abs_diff(f_uv.1) <= 1,
                "stripe_out_col={stripe_out_col}: UV mismatch oracle={o_uv:?} fast={f_uv:?}"
            );
            uv_pairs.push(f_uv);
        }
        assert_eq!(
            uv_pairs[0], uv_pairs[1],
            "RGSS tile boundary changed chroma output: {:?}",
            uv_pairs
        );

        // 14. Exact fallback hard-seam camera ownership (`blend_width=0.0`, cam1 bias 0.0294).
        let mut hard_seam_rig = CameraRig::dual_yaw(0.03, 0.0);
        hard_seam_rig.cameras[1].seam_bias_rad = 0.0294;
        let lens_hs = Lens::fisheye(cw, ch, 160.0, 160.0, 160.0, 90.0, [0.0; 4]);
        let mut hard_seam_exec = CpuExecutor::new(
            Calibration::new(
                vec![lens_hs.clone(), lens_hs],
                hard_seam_rig,
                Framing::default(),
            ),
            ViewportSize {
                width: 128,
                height: 72,
            },
            vec![(cw, ch); 2],
            false,
        )
        .unwrap();
        check_nv12(
            "exact-fallback-hard-seam-ownership",
            &mut hard_seam_exec,
            &bw_stereo,
            RenderPose {
                yaw: 0.0025,
                pitch: 0.0,
                fov_degrees: 65.0,
            },
            45.0,
        );

        // 15a. Direct seam 6-tap chroma filtering with alternating Cb=80/176 (in-gamut).
        let mut seam_alt_cb_uv = vec![128u8; (sw7 * (sh7 / 2)) as usize];
        for r in 0..(sh7 / 2) as usize {
            for c in 0..(sw7 / 2) as usize {
                seam_alt_cb_uv[r * sw7 as usize + c * 2] = if c % 2 == 0 { 80 } else { 176 };
                seam_alt_cb_uv[r * sw7 as usize + c * 2 + 1] = 128;
            }
        }
        let seam_alt_cb_cam = Arc::new(
            Nv12Data::new(
                (sw7, sh7),
                vec![128u8; (sw7 * sh7) as usize],
                seam_alt_cb_uv,
            )
            .unwrap(),
        );
        let (o_scb, f_scb) = check_nv12(
            "seam-direct-6tap-alternating-cb",
            &mut seam_rgss_exec,
            &FrameSet::Nv12(vec![seam_alt_cb_cam.clone(), seam_alt_cb_cam]),
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 90.0,
            },
            45.0,
        );
        let (_, _, scb_max_uv) = y_psnr_and_max_diffs(&o_scb, &f_scb, 256, 144);
        assert!(
            scb_max_uv <= 2,
            "seam direct 6-tap alternating Cb diverged from oracle (max_uv={scb_max_uv})"
        );

        // 15b. Clipped seam branch with alternating out-of-gamut Cr=16/240 across tile boundaries.
        let mut seam_oog_cr_uv = vec![128u8; (sw7 * (sh7 / 2)) as usize];
        for r in 0..(sh7 / 2) as usize {
            for c in 0..(sw7 / 2) as usize {
                seam_oog_cr_uv[r * sw7 as usize + c * 2] = 128;
                seam_oog_cr_uv[r * sw7 as usize + c * 2 + 1] = if c % 2 == 0 { 16 } else { 240 };
            }
        }
        let seam_oog_cr_cam = Arc::new(
            Nv12Data::new((sw7, sh7), vec![16u8; (sw7 * sh7) as usize], seam_oog_cr_uv).unwrap(),
        );
        let (o_scr, f_scr) = check_nv12(
            "seam-clipped-tile-boundary-halo-cr",
            &mut seam_rgss_exec,
            &FrameSet::Nv12(vec![seam_oog_cr_cam.clone(), seam_oog_cr_cam]),
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 90.0,
            },
            45.0,
        );
        let (_, _, scr_max_uv) = y_psnr_and_max_diffs(&o_scr, &f_scr, 256, 144);
        assert!(
            scr_max_uv <= 2,
            "seam clipped tile-edge Cr diverged from oracle (max_uv={scr_max_uv})"
        );

        // 16. Single-tap unconditional 6-tap chroma filtering (128x64 -> 100x50, Cb=[176,80,128,104]).
        let cb4 = [176u8, 80, 128, 104];
        let mut uv4 = vec![128u8; (tw * (th / 2)) as usize];
        for r in 0..(th / 2) as usize {
            for c in 0..(tw / 2) as usize {
                uv4[r * tw as usize + c * 2] = cb4[c % 4];
                uv4[r * tw as usize + c * 2 + 1] = 128;
            }
        }
        let cb4_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((tw, th), vec![128u8; (tw * th) as usize], uv4).unwrap(),
        )]);
        let mut eq100_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(tw, th)], eq_box, Framing::default()),
            ViewportSize {
                width: 100,
                height: 50,
            },
            vec![(tw, th)],
            false,
        )
        .unwrap();
        eq100_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(eq_box)))
            .unwrap();
        let (o_cb4, f_cb4) = check_nv12(
            "single-tap-unconditional-6tap-cb",
            &mut eq100_exec,
            &cb4_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, _, cb4_max_uv) = y_psnr_and_max_diffs(&o_cb4, &f_cb4, 100, 50);
        assert!(
            cb4_max_uv <= 1,
            "single-tap unconditional 6-tap Cb diverged from oracle (max_uv={cb4_max_uv})"
        );

        // 17. Wide-FOV 145° seam interpolation must preserve >= 45 dB Y-PSNR.
        check_nv12(
            "seam-wide-fov-145deg",
            &mut seam_rgss_exec,
            &FrameSet::Nv12(vec![cam7.clone(), cam7]),
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 145.0,
            },
            45.0,
        );

        // 18. Cropped panorama coverage edges must preserve neighboring chroma on both transitions
        // (`Uncovered -> Covered` and `Covered -> Uncovered`) even when aligned to tile boundaries.
        let mut cropped_uv = vec![0u8; (cw * (ch / 2)) as usize];
        for px in cropped_uv.chunks_exact_mut(2) {
            px[0] = 80;
            px[1] = 176;
        }
        let cropped_color_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((cw, ch), vec![128u8; (cw * ch) as usize], cropped_uv).unwrap(),
        )]);
        let mut cropped_edge_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Equirectangular {
                    lon_min: -0.5,
                    lon_max: 0.5,
                    lat_min: -0.25,
                    lat_max: 0.25,
                },
                Framing::default(),
            ),
            ViewportSize {
                width: 128,
                height: 64,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        for k in [0u32, 1, 3, 5, 7] {
            let pad = 0.5 + f64::from(k) * 0.002;
            cropped_edge_exec
                .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                    lon_min: -0.5 - pad,
                    lon_max: 0.5 + pad,
                    lat_min: -0.02,
                    lat_max: 0.02,
                })))
                .unwrap();
            let (o_ce, f_ce) = check_nv12(
                &format!("cropped-panorama-coverage-edges-k{k}"),
                &mut cropped_edge_exec,
                &cropped_color_frame,
                RenderPose::default(),
                45.0,
            );
            let (_, _, ce_max_uv) = y_psnr_and_max_diffs(&o_ce, &f_ce, 128, 64);
            assert!(
                ce_max_uv <= 1,
                "cropped panorama coverage edge lost chroma neighbor at k={k} (max_uv={ce_max_uv})"
            );
        }

        // 19. High-contrast mono projections under strong curvature (`Cylinder(v=±4)->Equirect`
        // and 150° FOV 360° antimeridian checkerboard) must keep >= 45 dB Y-PSNR.
        let mut hstripe_y = vec![0u8; (cw * ch) as usize];
        let mut checker_y = vec![0u8; (cw * ch) as usize];
        for r in 0..ch as usize {
            for c in 0..cw as usize {
                hstripe_y[r * cw as usize + c] = [32u8, 32, 224, 224][r % 4];
                checker_y[r * cw as usize + c] = if ((c / 2) + (r / 2)) % 2 == 0 {
                    20
                } else {
                    235
                };
            }
        }
        let hstripe_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((cw, ch), hstripe_y, vec![128u8; (cw * (ch / 2)) as usize]).unwrap(),
        )]);
        let checker_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((cw, ch), checker_y, vec![128u8; (cw * (ch / 2)) as usize]).unwrap(),
        )]);
        let mut mono_curv_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Cylinder {
                    lon_min: -std::f64::consts::FRAC_PI_2,
                    lon_max: std::f64::consts::FRAC_PI_2,
                    v_min: -4.0,
                    v_max: 4.0,
                },
                Framing::default(),
            ),
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        mono_curv_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: -std::f64::consts::FRAC_PI_2,
                lon_max: std::f64::consts::FRAC_PI_2,
                lat_min: -1.5,
                lat_max: 1.5,
            })))
            .unwrap();
        check_nv12(
            "mono-cyl-v4-to-eq-hstripes",
            &mut mono_curv_exec,
            &hstripe_frame,
            RenderPose::default(),
            45.0,
        );
        check_nv12(
            "mono-cyl-v4-to-eq-checker",
            &mut mono_curv_exec,
            &checker_frame,
            RenderPose::default(),
            45.0,
        );
        let mut eq360_hi_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Equirectangular::full_360(),
                Framing::default(),
            ),
            ViewportSize {
                width: 256,
                height: 144,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        check_nv12(
            "mono-eq360-antimerid-checker-fov150",
            &mut eq360_hi_exec,
            &checker_frame,
            RenderPose {
                yaw: 3.1155,
                pitch: 0.0,
                fov_degrees: 150.0,
            },
            45.0,
        );

        // 20. Exact f64 RGSS boundary tap rejection (`-0.500001` px must not round onto boundary).
        let mut edge_col_y = vec![235u8; (tw * th) as usize];
        for r in 0..th as usize {
            edge_col_y[r * tw as usize] = 16;
        }
        let edge_col_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((tw, th), edge_col_y, vec![128u8; (tw * (th / 2)) as usize]).unwrap(),
        )]);
        let lon_shift = 0.500001 / f64::from(tw);
        let mut rgss_edge_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(tw, th)], eq_box, Framing::default()),
            ViewportSize {
                width: 32,
                height: 16,
            },
            vec![(tw, th)],
            false,
        )
        .unwrap();
        rgss_edge_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: eq_box.lon_min - lon_shift,
                lon_max: eq_box.lon_max - lon_shift,
                lat_min: eq_box.lat_min,
                lat_max: eq_box.lat_max,
            })))
            .unwrap();
        let (o_re, f_re) = check_nv12(
            "exact-f64-rgss-boundary-tap-rejection",
            &mut rgss_edge_exec,
            &edge_col_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, re_max_y, _) = y_psnr_and_max_diffs(&o_re, &f_re, 32, 16);
        assert!(
            re_max_y <= 1,
            "RGSS boundary tap quantized onto edge (max_y={re_max_y})"
        );

        // 21. Single-rounding direct 6-tap chroma: exact rows `[128,128,128]` and `[128,129,129]` -> 128.
        let mut rnd_uv = vec![128u8; (tw * (th / 2)) as usize];
        for r in 0..(th / 2) as usize {
            for c in 0..(tw / 2) as usize {
                let cb = if r % 2 == 1 && c >= 16 { 130 } else { 128 };
                rnd_uv[r * tw as usize + c * 2] = cb;
                rnd_uv[r * tw as usize + c * 2 + 1] = 128;
            }
        }
        let rnd_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((tw, th), vec![128u8; (tw * th) as usize], rnd_uv).unwrap(),
        )]);
        let mut rnd_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(tw, th)], eq_box, Framing::default()),
            ViewportSize {
                width: tw,
                height: th,
            },
            vec![(tw, th)],
            false,
        )
        .unwrap();
        // Shift +0.5 source px in Y only so even rows hit exact chroma centers (`128`) and odd
        // rows hit exact midpoints (`128..129`), giving `[128,128,128]` / `[128,129,129]` at `c=16`.
        let dy_half = 0.5 * (eq_box.lat_max - eq_box.lat_min) / f64::from(th);
        rnd_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: eq_box.lon_min,
                lon_max: eq_box.lon_max,
                lat_min: eq_box.lat_min - dy_half,
                lat_max: eq_box.lat_max - dy_half,
            })))
            .unwrap();
        let (o_rnd, f_rnd) = check_nv12(
            "single-rounding-direct-6tap-chroma",
            &mut rnd_exec,
            &rnd_frame,
            RenderPose::default(),
            45.0,
        );
        // At chroma row `r=10` (luma rows 20,21), col `c=16` (`x=32`) sees `[128,128,128]` / `[128,129,129]`.
        let off_rnd = (tw * th) as usize + 10 * (tw as usize) + 16 * 2;
        assert_eq!(
            (o_rnd[off_rnd], f_rnd[off_rnd]),
            (128, 128),
            "direct 6-tap chroma double-rounded at exact 128/129 transition"
        );

        // 22. Narrow mono projection (`lon=±0.02`, `lat=±0.01`) with RGSS boundary tap at `-0.500001` px.
        let narrow_eq = Equirectangular {
            lon_min: -0.02,
            lon_max: 0.02,
            lat_min: -0.01,
            lat_max: 0.01,
        };
        let narrow_shift = 0.500001 * 0.04 / f64::from(tw);
        let mut narrow_rgss_exec = CpuExecutor::new(
            Calibration::new(vec![Lens::flat(tw, th)], narrow_eq, Framing::default()),
            ViewportSize {
                width: 32,
                height: 16,
            },
            vec![(tw, th)],
            false,
        )
        .unwrap();
        narrow_rgss_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: narrow_eq.lon_min - narrow_shift,
                lon_max: narrow_eq.lon_max - narrow_shift,
                lat_min: narrow_eq.lat_min,
                lat_max: narrow_eq.lat_max,
            })))
            .unwrap();
        let (o_nr, f_nr) = check_nv12(
            "narrow-mono-rgss-footprint-boundary",
            &mut narrow_rgss_exec,
            &edge_col_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, nr_max_y, _) = y_psnr_and_max_diffs(&o_nr, &f_nr, 32, 16);
        assert!(
            nr_max_y <= 1,
            "narrow mono RGSS tile crossed boundary with quantized tap check (max_y={nr_max_y})"
        );

        // 23. Higher-order odd KB4 distortion (`[-1.25, 16, 0, 0]`) vanishing at coarse quarter
        //     points (`tx = 0, 0.25, 0.5, 0.75, 1.0`) on a 64×16 super-tile must be caught by
        //     eighth-point residual probes instead of drifting across a sharp vertical edge.
        let (kb_w, kb_h) = (512u32, 512u32);
        let mut kb_y = vec![32u8; (kb_w * kb_h) as usize];
        for r in 0..kb_h as usize {
            for c in 233..kb_w as usize {
                kb_y[r * kb_w as usize + c] = 224;
            }
        }
        let kb_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new(
                (kb_w, kb_h),
                kb_y,
                vec![128u8; (kb_w * (kb_h / 2)) as usize],
            )
            .unwrap(),
        )]);
        let kb_lens = Lens::fisheye(
            kb_w,
            kb_h,
            128.0,
            128.0,
            256.25,
            256.0,
            [-1.25, 16.0, 0.0, 0.0],
        );
        let mut kb_exec = CpuExecutor::new(
            Calibration::new(vec![kb_lens], CameraRig::single(), Framing::default()),
            ViewportSize {
                width: 64,
                height: 16,
            },
            vec![(kb_w, kb_h)],
            false,
        )
        .unwrap();
        kb_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: -0.253_906_25,
                lon_max: 0.246_093_75,
                lat_min: -0.0008,
                lat_max: 0.0008,
            })))
            .unwrap();
        let (o_kb, f_kb) = check_nv12(
            "kb4-fifth-order-super-tile-probe",
            &mut kb_exec,
            &kb_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, kb_max_y, _) = y_psnr_and_max_diffs(&o_kb, &f_kb, 64, 16);
        assert!(
            kb_max_y <= 2,
            "super-tile missed fifth-order KB4 distortion at eighth-point (max_y={kb_max_y})"
        );

        // 24. Vertical fifth-order KB4 distortion (`fx=fy=30`, `[-1.25, 16, 0, 0]`, `lat=±4/15`)
        //     must be caught along the vertical axis on both super-tiles and subdivided base tiles.
        let mut kbv_y = vec![32u8; (kb_w * kb_h) as usize];
        for r in 251..kb_h as usize {
            for c in 0..kb_w as usize {
                kbv_y[r * kb_w as usize + c] = 224;
            }
        }
        let kbv_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new(
                (kb_w, kb_h),
                kbv_y,
                vec![128u8; (kb_w * (kb_h / 2)) as usize],
            )
            .unwrap(),
        )]);
        let kbv_lens = Lens::fisheye(
            kb_w,
            kb_h,
            30.0,
            30.0,
            256.0,
            256.0,
            [-1.25, 16.0, 0.0, 0.0],
        );
        let mut kbv_exec = CpuExecutor::new(
            Calibration::new(vec![kbv_lens], CameraRig::single(), Framing::default()),
            ViewportSize {
                width: 64,
                height: 16,
            },
            vec![(kb_w, kb_h)],
            false,
        )
        .unwrap();
        kbv_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: -0.000_032,
                lon_max: 0.000_032,
                lat_min: -4.0 / 15.0,
                lat_max: 4.0 / 15.0,
            })))
            .unwrap();
        let (o_kbv, f_kbv) = check_nv12(
            "kb4-fifth-order-vertical-probe",
            &mut kbv_exec,
            &kbv_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, kbv_max_y, _) = y_psnr_and_max_diffs(&o_kbv, &f_kbv, 64, 16);
        assert!(
            kbv_max_y <= 2,
            "vertical fifth-order KB4 distortion escaped residual probe (max_y={kbv_max_y})"
        );

        // 25. Mixed RGSS boundary (`1-tap <-> RGSS` between adjacent same-camera tiles): when a
        //     compatible cached halo is unavailable, exact left-column chroma fixup must run.
        let mut mix_uv = vec![128u8; (kb_w * (kb_h / 2)) as usize];
        for r in 0..(kb_h / 2) as usize {
            for c in 0..(kb_w / 2) as usize {
                // Sharp chroma transition around source X=369..370 (chroma col 184..185).
                mix_uv[r * kb_w as usize + c * 2] = if c >= 185 { 210 } else { 70 };
                mix_uv[r * kb_w as usize + c * 2 + 1] = if c >= 185 { 60 } else { 190 };
            }
        }
        let mix_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new((kb_w, kb_h), vec![128u8; (kb_w * kb_h) as usize], mix_uv).unwrap(),
        )]);
        let mix_lens = Lens::fisheye(
            kb_w,
            kb_h,
            370.0,
            370.0,
            255.36,
            256.0,
            [-50.0 / 37.0, 0.0, 0.0, 0.0],
        );
        let mut mix_exec = CpuExecutor::new(
            Calibration::new(vec![mix_lens], CameraRig::single(), Framing::default()),
            ViewportSize {
                width: 16,
                height: 16,
            },
            vec![(kb_w, kb_h)],
            false,
        )
        .unwrap();
        mix_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: 0.315,
                lon_max: 0.475,
                lat_min: -0.000_008,
                lat_max: 0.000_008,
            })))
            .unwrap();
        let (o_mix, f_mix) = check_nv12(
            "mixed-rgss-boundary-chroma-fixup",
            &mut mix_exec,
            &mix_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, _, mix_max_uv) = y_psnr_and_max_diffs(&o_mix, &f_mix, 16, 16);
        assert!(
            mix_max_uv <= 1,
            "mixed RGSS boundary chroma diverged from oracle (max_uv={mix_max_uv})"
        );

        // 26. Narrow angular span (`lat=±0.016`, `delta_rad < 0.02`) with extreme cubic KB4
        //     distortion (`fx=fy=500`, `[-500, 0, 0, 0]`) and near-zero sagitta must still run
        //     residual probes via the analytic KB4 cubic remainder bound.
        let kbn_lens = Lens::fisheye(
            kb_w,
            kb_h,
            500.0,
            500.0,
            256.0,
            256.0,
            [-500.0, 0.0, 0.0, 0.0],
        );
        let mut kbn_exec = CpuExecutor::new(
            Calibration::new(vec![kbn_lens], CameraRig::single(), Framing::default()),
            ViewportSize {
                width: 64,
                height: 16,
            },
            vec![(kb_w, kb_h)],
            false,
        )
        .unwrap();
        kbn_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: -0.000_032,
                lon_max: 0.000_032,
                lat_min: -0.016,
                lat_max: 0.016,
            })))
            .unwrap();
        let (o_kbn, f_kbn) = check_nv12(
            "kb4-narrow-extreme-cubic-probe",
            &mut kbn_exec,
            &kbv_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, kbn_max_y, _) = y_psnr_and_max_diffs(&o_kbn, &f_kbn, 64, 16);
        assert!(
            kbn_max_y <= 2,
            "narrow distorted KB4 tile bypassed residual probes (max_y={kbn_max_y})"
        );

        // 27. Seam2 mixed-RGSS boundary (`dual_yaw(0.0, 0.2)` with identical curved lenses):
        //     exact left-column chroma fixup must hold across seam tile boundaries too.
        let mix_seam_lens = Lens::fisheye(
            kb_w,
            kb_h,
            370.0,
            370.0,
            255.36,
            256.0,
            [-50.0 / 37.0, 0.0, 0.0, 0.0],
        );
        let mut mix_seam_exec = CpuExecutor::new(
            Calibration::new(
                vec![mix_seam_lens.clone(), mix_seam_lens],
                CameraRig::dual_yaw(0.0, 0.2),
                Framing::default(),
            ),
            ViewportSize {
                width: 16,
                height: 16,
            },
            vec![(kb_w, kb_h); 2],
            false,
        )
        .unwrap();
        mix_seam_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: 0.315,
                lon_max: 0.475,
                lat_min: -0.000_008,
                lat_max: 0.000_008,
            })))
            .unwrap();
        let FrameSet::Nv12(ref mix_cams) = mix_frame else {
            unreachable!()
        };
        let mix_seam_frame = FrameSet::Nv12(vec![mix_cams[0].clone(), mix_cams[0].clone()]);
        let (o_ms, f_ms) = check_nv12(
            "seam2-mixed-rgss-boundary-chroma-fixup",
            &mut mix_seam_exec,
            &mix_seam_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, _, ms_max_uv) = y_psnr_and_max_diffs(&o_ms, &f_ms, 16, 16);
        assert!(
            ms_max_uv <= 1,
            "seam2 mixed RGSS boundary chroma diverged from oracle (max_uv={ms_max_uv})"
        );

        // 28. High-zoom mono cylinder (`src_scale = 128` and `112`, narrow `lat ±0.016`, zero
        //     sagitta) with alternating luma rows must trigger residual probes and stay within
        //     `<= 2` codes via the strict 0.005 px residual tolerance.
        let (cyl_w, cyl_h) = (512u32, 4096u32);
        let mut cyl_z_y = vec![32u8; (cyl_w * cyl_h) as usize];
        for r in 0..cyl_h as usize {
            if r % 2 == 1 {
                cyl_z_y[r * cyl_w as usize..(r + 1) * cyl_w as usize].fill(224);
            }
        }
        let cyl_z_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new(
                (cyl_w, cyl_h),
                cyl_z_y,
                vec![128u8; (cyl_w * (cyl_h / 2)) as usize],
            )
            .unwrap(),
        )]);
        for (label, denom) in [
            ("high-zoom-cylinder-cubic-probe-128", 960.0_f64),
            ("high-zoom-cylinder-cubic-probe-112", 840.0_f64),
        ] {
            let cyl_v = 2048.0 * 0.015_f64.tan() / denom;
            let mut cyl_z_exec = CpuExecutor::new(
                Calibration::new(
                    vec![Lens::flat(cyl_w, cyl_h)],
                    Cylinder {
                        lon_min: -0.5,
                        lon_max: 0.5,
                        v_min: -cyl_v,
                        v_max: cyl_v,
                    },
                    Framing::default(),
                ),
                ViewportSize {
                    width: 16,
                    height: 16,
                },
                vec![(cyl_w, cyl_h)],
                false,
            )
            .unwrap();
            cyl_z_exec
                .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                    lon_min: -0.000_032,
                    lon_max: 0.000_032,
                    lat_min: -0.016,
                    lat_max: 0.016,
                })))
                .unwrap();
            let (o_cz, f_cz) = check_nv12(
                label,
                &mut cyl_z_exec,
                &cyl_z_frame,
                RenderPose::default(),
                45.0,
            );
            let (_, cz_max_y, _) = y_psnr_and_max_diffs(&o_cz, &f_cz, 16, 16);
            assert!(
                cz_max_y <= 2,
                "{label} bypassed or exceeded residual tolerance (max_y={cz_max_y})"
            );
        }

        // 29. 90°-rotated non-square distorted KB4 stream (`1024×8` stored -> `8×1024` displayed,
        //     `fx=0.02`, `fy=500`, `k1=-80`) must compute its cubic remainder bound from displayed
        //     dimensions (`pm.disp_size`), not stored dimensions.
        let (rot_sw, rot_sh) = (1024u32, 8u32);
        let mut rot_y = vec![32u8; (rot_sw * rot_sh) as usize];
        for r in 0..rot_sh as usize {
            for c in 0..rot_sw as usize {
                if c % 2 == 1 {
                    rot_y[r * rot_sw as usize + c] = 224;
                }
            }
        }
        let rot_frame = FrameSet::Nv12(vec![Arc::new(
            Nv12Data::new(
                (rot_sw, rot_sh),
                rot_y,
                vec![128u8; (rot_sw * (rot_sh / 2)) as usize],
            )
            .unwrap(),
        )]);
        let rot_lens = Lens::fisheye(8, 1024, 0.02, 500.0, 4.0, 512.0, [-80.0, 0.0, 0.0, 0.0]);
        let mut rot_exec = CpuExecutor::new(
            Calibration::new(vec![rot_lens], CameraRig::single(), Framing::default()),
            ViewportSize {
                width: 16,
                height: 16,
            },
            vec![(rot_sw, rot_sh)],
            false,
        )
        .unwrap();
        rot_exec.set_camera_rotations(&[90]).unwrap();
        rot_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: -0.000_032,
                lon_max: 0.000_032,
                lat_min: -0.014,
                lat_max: 0.014,
            })))
            .unwrap();
        let (o_rot, f_rot) = check_nv12(
            "kb4-rotated-90-nonsquare-cubic-probe",
            &mut rot_exec,
            &rot_frame,
            RenderPose::default(),
            45.0,
        );
        let (_, rot_max_y, _) = y_psnr_and_max_diffs(&o_rot, &f_rot, 16, 16);
        assert!(
            rot_max_y <= 2,
            "rotated non-square KB4 tile missed cubic remainder probe (max_y={rot_max_y})"
        );

        // 30. Curved same-RGSS `Seam2` boundary (`8×8`, `fx=fy=620`, `cx=204.45`, `k1=-60/31`,
        //     `lon=[0.315, 0.395]`, chroma step 72->184 at col 185): adjacent seam tiles must
        //     reuse exact boundary samples + taps instead of linearly extrapolating across curves.
        let mut seam_c_uv = vec![128u8; (kb_w * (kb_h / 2)) as usize];
        for r in 0..(kb_h / 2) as usize {
            for c in 0..(kb_w / 2) as usize {
                let v = if c >= 185 { 184 } else { 72 };
                seam_c_uv[r * kb_w as usize + c * 2] = v;
                seam_c_uv[r * kb_w as usize + c * 2 + 1] = v;
            }
        }
        let seam_c_cam = Arc::new(
            Nv12Data::new((kb_w, kb_h), vec![128u8; (kb_w * kb_h) as usize], seam_c_uv).unwrap(),
        );
        let seam_c_lens = Lens::fisheye(
            kb_w,
            kb_h,
            620.0,
            620.0,
            204.45,
            256.0,
            [-60.0 / 31.0, 0.0, 0.0, 0.0],
        );
        let mut seam_c_exec = CpuExecutor::new(
            Calibration::new(
                vec![seam_c_lens.clone(), seam_c_lens],
                CameraRig::dual_yaw(0.0, 0.2),
                Framing::default(),
            ),
            ViewportSize {
                width: 8,
                height: 8,
            },
            vec![(kb_w, kb_h); 2],
            false,
        )
        .unwrap();
        seam_c_exec
            .set_output_chart_override(Some(SphericalMap::Equirectangular(Equirectangular {
                lon_min: 0.315,
                lon_max: 0.395,
                lat_min: -0.000_008,
                lat_max: 0.000_008,
            })))
            .unwrap();
        let (o_sc, f_sc) = check_nv12(
            "seam2-curved-same-rgss-boundary-halo",
            &mut seam_c_exec,
            &FrameSet::Nv12(vec![seam_c_cam.clone(), seam_c_cam]),
            RenderPose::default(),
            45.0,
        );
        let (_, _, sc_max_uv) = y_psnr_and_max_diffs(&o_sc, &f_sc, 8, 8);
        assert!(
            sc_max_uv <= 1,
            "curved same-RGSS Seam2 boundary diverged from oracle (max_uv={sc_max_uv})"
        );
    }

    #[test]
    fn fast_realtime_parity_formats_fovs_crops_orientations_and_dynamic_poses() {
        use crate::projection::{CameraRig, Equirectangular};
        use crate::render::color::{ColorGradePreset, YuvMatrix};
        use crate::source::{CameraBinding, Nv12Data, P010Data, TileRect, Yuv420pData};
        use std::sync::Arc;

        fn smooth_nv12(w: u32, h: u32, phase: f64) -> Nv12Data {
            let mut y = vec![0u8; (w * h) as usize];
            for r in 0..h as usize {
                for c in 0..w as usize {
                    let v = 128.0
                        + 55.0 * (c as f64 * 0.03 + phase).sin()
                        + 35.0 * (r as f64 * 0.025 + phase * 0.5).cos();
                    y[r * w as usize + c] = v.round().clamp(24.0, 228.0) as u8;
                }
            }
            let mut uv = vec![128u8; (w * (h / 2)) as usize];
            for r in 0..(h / 2) as usize {
                for c in 0..(w / 2) as usize {
                    let cb = 128.0 + 28.0 * (c as f64 * 0.04 + phase).sin();
                    let cr = 128.0 + 28.0 * (r as f64 * 0.04 + phase).cos();
                    uv[r * w as usize + c * 2] = cb.round().clamp(40.0, 216.0) as u8;
                    uv[r * w as usize + c * 2 + 1] = cr.round().clamp(40.0, 216.0) as u8;
                }
            }
            Nv12Data::new((w, h), y, uv).unwrap()
        }

        fn nv12_to_yuv420p(src: &Nv12Data) -> Yuv420pData {
            let (w, h) = (src.size().0 as usize, src.size().1 as usize);
            let mut u = vec![0u8; (w / 2) * (h / 2)];
            let mut v = vec![0u8; (w / 2) * (h / 2)];
            for (i, px) in src.uv_plane().chunks_exact(2).enumerate() {
                u[i] = px[0];
                v[i] = px[1];
            }
            Yuv420pData {
                size: src.size(),
                y: src.y_plane().to_vec(),
                u,
                v,
            }
        }

        fn compare_420(
            label: &str,
            reference: &[u8],
            candidate: &[u8],
            w: usize,
            h: usize,
            min_y_psnr: f64,
            min_uv_psnr: f64,
            max_mean_abs: f64,
        ) {
            assert_eq!(
                reference.len(),
                candidate.len(),
                "{label}: buffer size mismatch"
            );
            let y_len = w * h;
            let (mut y_sum, mut y_sq) = (0u64, 0u64);
            for (&a, &b) in reference[..y_len].iter().zip(&candidate[..y_len]) {
                let d = u64::from(a.abs_diff(b));
                y_sum += d;
                y_sq += d * d;
            }
            let (mut uv_sum, mut uv_sq) = (0u64, 0u64);
            for (&a, &b) in reference[y_len..].iter().zip(&candidate[y_len..]) {
                let d = u64::from(a.abs_diff(b));
                uv_sum += d;
                uv_sq += d * d;
            }
            let y_mean = y_sum as f64 / y_len as f64;
            let uv_mean = uv_sum as f64 / (y_len / 2) as f64;
            let psnr = |sq: u64, n: usize| {
                if sq == 0 {
                    99.0
                } else {
                    10.0 * (255.0 * 255.0 / (sq as f64 / n as f64)).log10()
                }
            };
            let y_psnr = psnr(y_sq, y_len);
            let uv_psnr = psnr(uv_sq, y_len / 2);
            assert!(
                y_psnr >= min_y_psnr
                    && uv_psnr >= min_uv_psnr
                    && y_mean <= max_mean_abs
                    && uv_mean <= max_mean_abs,
                "{label}: Y-PSNR={y_psnr:.2} dB (mean={y_mean:.3}), UV-PSNR={uv_psnr:.2} dB (mean={uv_mean:.3})"
            );
        }

        // 1. Stereo dual-camera rig across NV12->NV12, NV12->YUV420P, YUV420P->NV12,
        //    FOVs 20°, 30°, 48° (minification + SingleCam + Seam2), and wide FOV 130° (Uncovered + ExactPixel).
        let (cw, ch) = (512u32, 288u32);
        let (ow, oh) = (256u32, 144u32);
        let lens = Lens::fisheye(
            cw,
            ch,
            cw as f64 * 0.5,
            cw as f64 * 0.5,
            cw as f64 * 0.5,
            ch as f64 * 0.5,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.08),
            Framing {
                yaw: 0.0,
                tilt: 0.1,
                roll: -0.05,
            },
        );
        let left_nv12 = Arc::new(smooth_nv12(cw, ch, 0.0));
        let right_nv12 = Arc::new(smooth_nv12(cw, ch, 0.9));
        let nv12_frames = FrameSet::Nv12(vec![left_nv12.clone(), right_nv12.clone()]);
        let yuv_frames = FrameSet::Yuv420p(vec![
            Arc::new(nv12_to_yuv420p(&left_nv12)),
            Arc::new(nv12_to_yuv420p(&right_nv12)),
        ]);

        let mut exec = CpuExecutor::new(
            cal.clone(),
            ViewportSize {
                width: ow,
                height: oh,
            },
            vec![(cw, ch); 2],
            false,
        )
        .unwrap();
        let color = YuvColor::default();
        let bytes = (ow as usize) * (oh as usize) * 3 / 2;
        let mut ref_buf = vec![0u8; bytes];
        let mut fast_buf = vec![0u8; bytes];

        for (label, frames, fmt) in [
            ("nv12->nv12", &nv12_frames, PixelFormat::Nv12),
            ("nv12->yuv420p", &nv12_frames, PixelFormat::Yuv420p),
            ("yuv420p->nv12", &yuv_frames, PixelFormat::Nv12),
        ] {
            for (pose_name, pose) in [
                (
                    "fov20-pan",
                    RenderPose {
                        yaw: 0.15,
                        pitch: -0.05,
                        fov_degrees: 20.0,
                    },
                ),
                (
                    "fov30-seam",
                    RenderPose {
                        yaw: 0.0,
                        pitch: 0.04,
                        fov_degrees: 30.0,
                    },
                ),
                (
                    "fov48-minify",
                    RenderPose {
                        yaw: -0.1,
                        pitch: 0.0,
                        fov_degrees: 48.0,
                    },
                ),
                (
                    "fov130-uncovered-exact",
                    RenderPose {
                        yaw: 0.2,
                        pitch: 0.35,
                        fov_degrees: 130.0,
                    },
                ),
            ] {
                exec.set_render_quality(CpuRenderQuality::Reference);
                exec.render_delivery_into(frames, pose, (ow, oh), color, fmt, &mut ref_buf)
                    .unwrap();
                exec.set_render_quality(CpuRenderQuality::FastRealtime);
                exec.render_delivery_into(frames, pose, (ow, oh), color, fmt, &mut fast_buf)
                    .unwrap();
                compare_420(
                    &format!("{label}/{pose_name}"),
                    &ref_buf,
                    &fast_buf,
                    ow as usize,
                    oh as usize,
                    36.0,
                    36.0,
                    1.5,
                );
            }
        }

        // 2. Cropped StreamLayout + rotated camera orientations (90° and 180°).
        let stacked_w = cw * 2;
        let stacked_h = ch;
        let stacked_src = Arc::new(smooth_nv12(stacked_w, stacked_h, 0.3));
        let stacked_frames = FrameSet::Nv12(vec![stacked_src]);
        let cropped_layout = StreamLayout {
            stream_sizes: vec![(stacked_w, stacked_h)],
            cameras: vec![
                CameraBinding {
                    stream: 0,
                    rect: Some(TileRect::new(0, 0, cw, ch)),
                },
                CameraBinding {
                    stream: 0,
                    rect: Some(TileRect::new(cw, 0, cw, ch)),
                },
            ],
        };
        let mut crop_exec = CpuExecutor::new(
            cal.clone(),
            ViewportSize {
                width: ow,
                height: oh,
            },
            cropped_layout,
            false,
        )
        .unwrap();
        crop_exec.set_camera_rotations(&[180, 180]).unwrap();
        let crop_pose = RenderPose {
            yaw: 0.05,
            pitch: -0.04,
            fov_degrees: 48.0,
        };
        crop_exec.set_render_quality(CpuRenderQuality::Reference);
        crop_exec
            .render_delivery_into(
                &stacked_frames,
                crop_pose,
                (ow, oh),
                color,
                PixelFormat::Nv12,
                &mut ref_buf,
            )
            .unwrap();
        crop_exec.set_render_quality(CpuRenderQuality::FastRealtime);
        crop_exec
            .render_delivery_into(
                &stacked_frames,
                crop_pose,
                (ow, oh),
                color,
                PixelFormat::Nv12,
                &mut fast_buf,
            )
            .unwrap();
        compare_420(
            "cropped-rot180",
            &ref_buf,
            &fast_buf,
            ow as usize,
            oh as usize,
            36.0,
            36.0,
            1.5,
        );

        // 3. 360° mono Equirectangular across antimeridian + pole (exercises ExactPixel mono wrap).
        let mono_src = Arc::new(smooth_nv12(cw, ch, 0.4));
        let mono_frames = FrameSet::Nv12(vec![mono_src]);
        let mut mono_exec = CpuExecutor::new(
            Calibration::new(
                vec![Lens::flat(cw, ch)],
                Equirectangular::full_360(),
                Framing::default(),
            ),
            ViewportSize {
                width: ow,
                height: oh,
            },
            vec![(cw, ch)],
            false,
        )
        .unwrap();
        let wrap_pose = RenderPose {
            yaw: std::f32::consts::PI - 0.05,
            pitch: 0.4,
            fov_degrees: 65.0,
        };
        mono_exec.set_render_quality(CpuRenderQuality::Reference);
        mono_exec
            .render_delivery_into(
                &mono_frames,
                wrap_pose,
                (ow, oh),
                color,
                PixelFormat::Nv12,
                &mut ref_buf,
            )
            .unwrap();
        mono_exec.set_render_quality(CpuRenderQuality::FastRealtime);
        mono_exec
            .render_delivery_into(
                &mono_frames,
                wrap_pose,
                (ow, oh),
                color,
                PixelFormat::Nv12,
                &mut fast_buf,
            )
            .unwrap();
        compare_420(
            "mono-360-antimeridian-pole",
            &ref_buf,
            &fast_buf,
            ow as usize,
            oh as usize,
            35.0,
            35.0,
            1.5,
        );

        // 4. Non-direct fallback paths (graded, matrix-converting, and P010) stay valid in FastRealtime.
        let mut fallback_exec = CpuExecutor::new(
            cal,
            ViewportSize {
                width: ow,
                height: oh,
            },
            vec![(cw, ch); 2],
            false,
        )
        .unwrap();
        fallback_exec.set_render_quality(CpuRenderQuality::FastRealtime);
        fallback_exec
            .set_color_grade(ColorGradePreset::Daylight.static_grade().unwrap())
            .unwrap();
        fallback_exec
            .render_delivery_into(
                &nv12_frames,
                crop_pose,
                (ow, oh),
                color,
                PixelFormat::Nv12,
                &mut fast_buf,
            )
            .unwrap();
        assert!(fast_buf.iter().any(|&b| b != 16 && b != 128));

        fallback_exec.set_color_grade(ColorGrade::IDENTITY).unwrap();
        fallback_exec.set_source_color(YuvColor {
            matrix: YuvMatrix::Bt601,
            ..Default::default()
        });
        fallback_exec
            .render_delivery_into(
                &nv12_frames,
                crop_pose,
                (ow, oh),
                color,
                PixelFormat::Nv12,
                &mut fast_buf,
            )
            .unwrap();

        let p010_cam = Arc::new(P010Data {
            size: (cw, ch),
            y: vec![512u16 << 6; (cw * ch) as usize],
            uv: vec![512u16 << 6; (cw * (ch / 2)) as usize],
        });
        let p010_frames = FrameSet::P010(vec![p010_cam.clone(), p010_cam]);
        fallback_exec.set_source_color(YuvColor {
            samples: YuvSampleFormat::P010,
            ..Default::default()
        });
        fallback_exec
            .render_delivery_into(
                &p010_frames,
                crop_pose,
                (ow, oh),
                color,
                PixelFormat::Nv12,
                &mut fast_buf,
            )
            .unwrap();
    }

    #[test]
    fn render_quality_switching_invalidates_cached_plan_and_restores_reference_exactness() {
        use crate::projection::CameraRig;
        use crate::source::Nv12Data;
        use crate::stitch::Executor;
        use std::sync::Arc;

        let (cw, ch) = (512u32, 288u32);
        let (ow, oh) = (192u32, 108u32);
        let lens = Lens::fisheye(
            cw,
            ch,
            cw as f64 * 0.5,
            cw as f64 * 0.5,
            cw as f64 * 0.5,
            ch as f64 * 0.5,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.08),
            Framing::default(),
        );
        let cam = Arc::new(
            Nv12Data::new(
                (cw, ch),
                (0..(cw * ch) as usize)
                    .map(|i| (32 + ((i * 7) % 180)) as u8)
                    .collect(),
                (0..(cw * (ch / 2)) as usize)
                    .map(|i| (80 + ((i * 5) % 96)) as u8)
                    .collect(),
            )
            .unwrap(),
        );
        let frames = FrameSet::Nv12(vec![cam.clone(), cam]);

        let mut executor = Executor::Cpu(Box::new(
            CpuExecutor::new(
                cal,
                ViewportSize {
                    width: ow,
                    height: oh,
                },
                vec![(cw, ch); 2],
                false,
            )
            .unwrap(),
        ));
        assert!(executor.cpu().is_some());
        let exec = executor.cpu_mut().unwrap();
        assert_eq!(exec.render_quality(), CpuRenderQuality::Reference);

        let pose = RenderPose {
            yaw: 0.0,
            pitch: 0.0,
            fov_degrees: 55.0,
        };
        let color = YuvColor::default();
        let bytes = (ow as usize) * (oh as usize) * 3 / 2;
        let mut ref1 = vec![0u8; bytes];
        let mut ref2 = vec![0u8; bytes];
        let mut fast1 = vec![0u8; bytes];
        let mut fast2 = vec![0u8; bytes];
        let mut ref_after = vec![0u8; bytes];

        // Two static-pose frames populate `cached_plan` with `fast_realtime == false`.
        exec.render_delivery_into(&frames, pose, (ow, oh), color, PixelFormat::Nv12, &mut ref1)
            .unwrap();
        exec.render_delivery_into(&frames, pose, (ow, oh), color, PixelFormat::Nv12, &mut ref2)
            .unwrap();
        assert_eq!(ref1, ref2);
        assert!(
            exec.cached_plan
                .as_ref()
                .is_some_and(|p| !p.key.fast_realtime)
        );

        // Switching to FastRealtime invalidates the cached plan immediately.
        exec.set_render_quality(CpuRenderQuality::FastRealtime);
        assert_eq!(exec.render_quality(), CpuRenderQuality::FastRealtime);
        assert!(exec.cached_plan.is_none());
        exec.render_delivery_into(
            &frames,
            pose,
            (ow, oh),
            color,
            PixelFormat::Nv12,
            &mut fast1,
        )
        .unwrap();
        exec.render_delivery_into(
            &frames,
            pose,
            (ow, oh),
            color,
            PixelFormat::Nv12,
            &mut fast2,
        )
        .unwrap();
        assert_eq!(fast1, fast2);
        assert!(
            exec.cached_plan
                .as_ref()
                .is_some_and(|p| p.key.fast_realtime)
        );
        assert_ne!(
            ref1, fast1,
            "FastRealtime should differ from RGSS/cosited Reference on high-frequency pattern"
        );

        // Switching back to Reference invalidates cache and restores bit-exact Reference output.
        exec.set_render_quality(CpuRenderQuality::Reference);
        assert!(exec.cached_plan.is_none());
        exec.render_delivery_into(
            &frames,
            pose,
            (ow, oh),
            color,
            PixelFormat::Nv12,
            &mut ref_after,
        )
        .unwrap();
        assert_eq!(ref1, ref_after);

        // Exercise Session delegation methods too.
        let mut session = crate::Session::with_executor(executor);
        session.set_cpu_render_quality(CpuRenderQuality::FastRealtime);
        assert!(session.set_cpu_worker_threads(Some(0)).is_err());
        session.set_cpu_worker_threads(Some(1)).unwrap();
        session.render_frame(&frames, pose, Some(0)).unwrap();
    }

    #[test]
    fn worker_threads_validation_inline_mode_and_parallel_determinism() {
        use crate::projection::CameraRig;
        use crate::source::Nv12Data;
        use std::sync::Arc;

        // Viewport >= PARALLEL_PIXEL_THRESHOLD (384 * 216 = 82,944 >= 65,536).
        let (cw, ch) = (512u32, 288u32);
        let (ow, oh) = (384u32, 216u32);
        let lens = Lens::fisheye(
            cw,
            ch,
            cw as f64 * 0.5,
            cw as f64 * 0.5,
            cw as f64 * 0.5,
            ch as f64 * 0.5,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.08),
            Framing::default(),
        );
        let cam = Arc::new(
            Nv12Data::new(
                (cw, ch),
                (0..(cw * ch) as usize)
                    .map(|i| (24 + ((i * 13) % 200)) as u8)
                    .collect(),
                (0..(cw * (ch / 2)) as usize)
                    .map(|i| (64 + ((i * 11) % 128)) as u8)
                    .collect(),
            )
            .unwrap(),
        );
        let frames = FrameSet::Nv12(vec![cam.clone(), cam]);

        let mut exec = CpuExecutor::new(
            cal,
            ViewportSize {
                width: ow,
                height: oh,
            },
            vec![(cw, ch); 2],
            false,
        )
        .unwrap();
        assert_eq!(exec.worker_threads(), None);
        assert!(matches!(
            exec.set_worker_threads(Some(0)),
            Err(StitchError::InvalidConfig(_))
        ));
        assert_eq!(exec.worker_threads(), None);

        let pose = RenderPose {
            yaw: 0.05,
            pitch: -0.03,
            fov_degrees: 48.0,
        };
        let color = YuvColor::default();
        let bytes = (ow as usize) * (oh as usize) * 3 / 2;

        for quality in [CpuRenderQuality::Reference, CpuRenderQuality::FastRealtime] {
            exec.set_render_quality(quality);

            exec.set_worker_threads(Some(1)).unwrap();
            assert_eq!(exec.worker_threads(), Some(1));
            let mut out1 = vec![0u8; bytes];
            exec.render_delivery_into(&frames, pose, (ow, oh), color, PixelFormat::Nv12, &mut out1)
                .unwrap();
            assert!(
                exec.worker_pool.is_none(),
                "Some(1) must execute inline with zero spawned worker threads"
            );

            for cfg in [Some(2), Some(4), None] {
                exec.set_worker_threads(cfg).unwrap();
                assert_eq!(exec.worker_threads(), cfg);
                assert!(
                    exec.worker_pool.is_none(),
                    "changing worker_threads must drop previous pool"
                );
                let mut out_n = vec![0u8; bytes];
                exec.render_delivery_into(
                    &frames,
                    pose,
                    (ow, oh),
                    color,
                    PixelFormat::Nv12,
                    &mut out_n,
                )
                .unwrap();
                if let Some(n) = cfg {
                    assert_eq!(exec.worker_pool.as_ref().map(|p| p.worker_count()), Some(n));
                }
                assert_eq!(
                    out1, out_n,
                    "quality={quality:?}, threads={cfg:?} must be bit-identical to Some(1)"
                );
            }

            // Switching back to Some(1) drops the pool and stays inline.
            exec.set_worker_threads(Some(1)).unwrap();
            assert!(exec.worker_pool.is_none());
            let mut out1_again = vec![0u8; bytes];
            exec.render_delivery_into(
                &frames,
                pose,
                (ow, oh),
                color,
                PixelFormat::Nv12,
                &mut out1_again,
            )
            .unwrap();
            assert!(exec.worker_pool.is_none());
            assert_eq!(out1, out1_again);
        }
    }

    #[test]
    fn strided_external_nv12_matches_packed_bit_for_bit_across_all_cpu_paths() {
        use crate::render::color::YuvMatrix;
        use crate::source::{Nv12Data, Nv12PlaneBuffer};
        use std::sync::Arc;

        struct ExternalStridedNv12 {
            size: (u32, u32),
            y: Vec<u8>,
            uv: Vec<u8>,
            y_stride: usize,
            uv_stride: usize,
        }

        impl Nv12PlaneBuffer for ExternalStridedNv12 {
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
                // Fill every padding byte with non-zero sentinel junk so any stride bug flips output.
                let mut dst: Vec<u8> = (0..len)
                    .map(|i| match i % 4 {
                        0 => 0xAA,
                        1 => 0x55,
                        2 => 0xFE,
                        _ => 0x01,
                    })
                    .collect();
                for r in 0..rows {
                    dst[r * stride..r * stride + row_bytes]
                        .copy_from_slice(&src[r * row_bytes..(r + 1) * row_bytes]);
                }
                dst
            };

        let (cw, ch) = (192u32, 108u32);
        let (ow, oh) = (160u32, 90u32);
        let lens = Lens::fisheye(
            cw,
            ch,
            f64::from(cw) * 0.55,
            f64::from(cw) * 0.55,
            f64::from(cw) * 0.5,
            f64::from(ch) * 0.5,
            [0.0; 4],
        );
        let cal = Calibration::new(
            vec![lens.clone(), lens],
            crate::projection::CameraRig::dual_yaw(70.0_f64.to_radians(), 0.12),
            Framing::default(),
        );

        let make_packed = |phase: usize| {
            let mut y = vec![0u8; (cw * ch) as usize];
            let mut uv = vec![0u8; (cw * (ch / 2)) as usize];
            for r in 0..ch as usize {
                for c in 0..cw as usize {
                    y[r * cw as usize + c] =
                        (24 + ((c * 3 + r * 5 + phase * 37 + ((c ^ r) & 15)) % 200)) as u8;
                }
            }
            for r in 0..(ch / 2) as usize {
                for c in 0..(cw / 2) as usize {
                    uv[r * cw as usize + c * 2] = (48 + ((c * 7 + r * 3 + phase * 29) % 160)) as u8;
                    uv[r * cw as usize + c * 2 + 1] =
                        (208 - ((c * 5 + r * 9 + phase * 19) % 160)) as u8;
                }
            }
            Nv12Data::new((cw, ch), y, uv).unwrap()
        };

        let packed_cams = [Arc::new(make_packed(0)), Arc::new(make_packed(1))];
        let packed_frames = FrameSet::Nv12(packed_cams.to_vec());

        // Test both 64/256-byte aligned full-row padding and exact-minimum (zero trailing padding)
        // non-power-of-two strides.
        let stride_cases = [
            ("aligned-64-256", 256usize, 256usize, false),
            (
                "exact-min-unaligned",
                cw as usize + 19,
                cw as usize + 37,
                true,
            ),
        ];
        let poses = [
            RenderPose {
                yaw: 0.0,
                pitch: 0.0,
                fov_degrees: 95.0,
            },
            RenderPose {
                yaw: 0.35,
                pitch: -0.1,
                fov_degrees: 55.0,
            },
        ];
        let delivery_color = YuvColor::delivery(YuvMatrix::Bt709);
        let delivery_bytes = (ow * oh * 3 / 2) as usize;

        for (label, y_stride, uv_stride, exact_min) in stride_cases {
            let ext_cams: Vec<Arc<Nv12Data>> = packed_cams
                .iter()
                .map(|src| {
                    Arc::new(
                        Nv12Data::from_external(ExternalStridedNv12 {
                            size: (cw, ch),
                            y: pad_plane(
                                src.y_plane(),
                                cw as usize,
                                ch as usize,
                                y_stride,
                                exact_min,
                            ),
                            uv: pad_plane(
                                src.uv_plane(),
                                cw as usize,
                                (ch / 2) as usize,
                                uv_stride,
                                exact_min,
                            ),
                            y_stride,
                            uv_stride,
                        })
                        .unwrap(),
                    )
                })
                .collect();
            let ext_frames = FrameSet::Nv12(ext_cams.clone());

            for graded in [false, true] {
                let mut exec = CpuExecutor::new(
                    cal.clone(),
                    ViewportSize {
                        width: ow,
                        height: oh,
                    },
                    vec![(cw, ch); 2],
                    false,
                )
                .unwrap();
                if graded {
                    exec.set_color_grade(ColorGrade {
                        exposure_ev: 0.25,
                        contrast: 0.15,
                        saturation: 0.15,
                        ..ColorGrade::IDENTITY
                    })
                    .unwrap();
                }

                for pose in poses {
                    // 1. CpuExecutor::stitch (RGBA)
                    let packed_planes: Vec<_> = packed_cams.iter().map(|c| c.as_planes()).collect();
                    let ext_planes: Vec<_> = ext_cams.iter().map(|c| c.as_planes()).collect();
                    let rgba_ref = exec.stitch(&packed_planes, pose).unwrap();
                    let rgba_ext = exec.stitch(&ext_planes, pose).unwrap();
                    assert_eq!(rgba_ref, rgba_ext, "{label} graded={graded} RGBA mismatch");

                    // 2. Direct NV12 & YUV420P delivery across Reference and FastRealtime
                    for quality in [CpuRenderQuality::Reference, CpuRenderQuality::FastRealtime] {
                        exec.set_render_quality(quality);
                        for fmt in [PixelFormat::Nv12, PixelFormat::Yuv420p] {
                            let mut ref_out = vec![0u8; delivery_bytes];
                            let mut ext_out = vec![0u8; delivery_bytes];
                            exec.render_delivery_into(
                                &packed_frames,
                                pose,
                                (ow, oh),
                                delivery_color,
                                fmt,
                                &mut ref_out,
                            )
                            .unwrap();
                            exec.render_delivery_into(
                                &ext_frames,
                                pose,
                                (ow, oh),
                                delivery_color,
                                fmt,
                                &mut ext_out,
                            )
                            .unwrap();
                            assert_eq!(
                                ref_out, ext_out,
                                "{label} graded={graded} quality={quality:?} fmt={fmt:?} mismatch"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cpu_strided_output_planes_match_packed_across_formats_modes_and_unpadded_last_row() {
        use std::sync::Arc;

        use crate::source::Nv12Data;
        use crate::stitch::test_support::{calib, rp};

        let (cw, ch, ow, oh) = (96u32, 64u32, 64u32, 42u32);
        let (w, h) = (ow as usize, oh as usize);
        let cal = calib(cw, ch);
        let cams: Vec<Arc<Nv12Data>> = (0..2)
            .map(|cam| {
                let y = (0..(cw * ch) as usize)
                    .map(|i| {
                        (16 + ((i % cw as usize) * 3 + (i / cw as usize) * 5 + cam * 41) % 210)
                            as u8
                    })
                    .collect();
                let uv = (0..(cw * ch / 2) as usize)
                    .map(|i| (96 + ((i + cam * 17) % 64)) as u8)
                    .collect();
                Arc::new(Nv12Data::new((cw, ch), y, uv).unwrap())
            })
            .collect();
        let frames = FrameSet::Nv12(cams);
        let color = YuvColor::default();
        let delivery_bytes = crate::sink::DeliveryFormat::Nv12
            .frame_bytes(ow, oh)
            .unwrap();
        let pose = rp(0.08, -0.04, 72.0);
        let check_plane =
            |buf: &[u8], expected: &[u8], row_w: usize, rows: usize, stride: usize, pad: u8| {
                for r in 0..rows {
                    assert_eq!(
                        &buf[r * stride..r * stride + row_w],
                        &expected[r * row_w..(r + 1) * row_w]
                    );
                    if r + 1 < rows {
                        assert!(
                            buf[r * stride + row_w..(r + 1) * stride]
                                .iter()
                                .all(|&b| b == pad)
                        );
                    }
                }
            };

        for graded in [false, true] {
            let mut exec = CpuExecutor::new(
                cal.clone(),
                ViewportSize {
                    width: ow,
                    height: oh,
                },
                vec![(cw, ch); 2],
                false,
            )
            .unwrap();
            if graded {
                exec.set_color_grade(ColorGrade {
                    exposure_ev: 0.25,
                    contrast: 0.15,
                    ..ColorGrade::IDENTITY
                })
                .unwrap();
            }
            for quality in [CpuRenderQuality::Reference, CpuRenderQuality::FastRealtime] {
                exec.set_render_quality(quality);
                let (mut packed, y_stride, uv_stride) = (vec![0u8; delivery_bytes], w + 19, w + 11);

                // NV12 strided with unpadded final row.
                exec.render_delivery_into(
                    &frames,
                    pose,
                    (ow, oh),
                    color,
                    PixelFormat::Nv12,
                    &mut packed,
                )
                .unwrap();
                let (mut y, mut uv) = (
                    vec![0xA5; (h - 1) * y_stride + w],
                    vec![0x5A; (h / 2 - 1) * uv_stride + w],
                );
                exec.render_delivery_into_planes(
                    &frames,
                    pose,
                    (ow, oh),
                    color,
                    HostOutputPlanesMut::Nv12 {
                        y: &mut y,
                        y_stride,
                        uv: &mut uv,
                        uv_stride,
                    },
                )
                .unwrap();
                check_plane(&y, &packed[..w * h], w, h, y_stride, 0xA5);
                check_plane(&uv, &packed[w * h..], w, h / 2, uv_stride, 0x5A);

                // Planar YUV420P strided with asymmetric U/V strides and unpadded final row.
                exec.render_delivery_into(
                    &frames,
                    pose,
                    (ow, oh),
                    color,
                    PixelFormat::Yuv420p,
                    &mut packed,
                )
                .unwrap();
                let (u_stride, v_stride) = (w / 2 + 7, w / 2 + 13);
                let mut y2 = vec![0xB4; (h - 1) * y_stride + w];
                let mut u2 = vec![0xC3; (h / 2 - 1) * u_stride + w / 2];
                let mut v2 = vec![0xD2; (h / 2 - 1) * v_stride + w / 2];
                exec.render_delivery_into_planes(
                    &frames,
                    pose,
                    (ow, oh),
                    color,
                    HostOutputPlanesMut::Yuv420p {
                        y: &mut y2,
                        y_stride,
                        u: &mut u2,
                        u_stride,
                        v: &mut v2,
                        v_stride,
                    },
                )
                .unwrap();
                let u_off = w * h;
                let v_off = u_off + (w / 2) * (h / 2);
                check_plane(&y2, &packed[..u_off], w, h, y_stride, 0xB4);
                check_plane(&u2, &packed[u_off..v_off], w / 2, h / 2, u_stride, 0xC3);
                check_plane(&v2, &packed[v_off..], w / 2, h / 2, v_stride, 0xD2);
            }
        }
    }
}
