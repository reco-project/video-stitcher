//! CPU software stitching backend: validated calibration and float spherical gather.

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
use crate::source::StreamLayout;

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
        })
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
        self.calib = calibration;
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

/// Render one tightly packed NV12 frame per physical stream through any [`SphericalMap`].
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
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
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
    let (ux, vy) = (u * uw as f64 - 0.5, v * uh as f64 - 0.5);
    let y = bilerp(w, h, u * w as f64 - 0.5, v * h as f64 - 0.5, |x, y| {
        p.y[y * w + x] as f64
    }) / 255.0;
    let cb = bilerp(uw, uh, ux, vy, |x, y| p.uv[y * w + x * 2] as f64) / 255.0;
    let cr = bilerp(uw, uh, ux, vy, |x, y| p.uv[y * w + x * 2 + 1] as f64) / 255.0;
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
            Nv12Planes { y: &y, uv: &uv },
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
            &[Nv12Planes { y: &sy, uv: &suv }],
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
            Nv12Planes { y: &y0, uv: &uv0 },
            Nv12Planes { y: &y1, uv: &uv1 },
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
}
