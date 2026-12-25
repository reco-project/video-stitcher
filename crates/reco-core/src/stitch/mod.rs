//! Stitch backends: CPU software gather, unified GPU wgpu pipeline, and custom executors.

mod cpu;
#[cfg(feature = "gpu")]
mod gpu;

pub use cpu::{CpuExecutor, CpuRenderQuality};
#[cfg(feature = "gpu")]
pub use gpu::{GpuExecutor, GpuExecutorConfig};

use std::any::Any;

use crate::calibration::{Calibration, Projection};
use crate::geometry::RenderPose;
#[cfg(feature = "gpu")]
use crate::gpu::GpuError;
use crate::projection::SphericalMap;
#[cfg(feature = "gpu")]
use crate::render::PipelineError;
use crate::render::color::{ColorGrade, ColorGradeMode, ColorMatchMode, OutputColorMode, YuvColor};
use crate::render::planes::Nv12Planes;
use crate::render::viewport::ViewportSize;
use crate::sink::{DeliveryFormat, DeliveryTarget};
use crate::source::{FrameSet, StreamLayout};

/// Errors a stitch backend can return.
#[derive(Debug, Clone, thiserror::Error)]
pub enum StitchError {
    /// The GPU pipeline failed to record or upload a frame.
    #[cfg(feature = "gpu")]
    #[error("gpu pipeline: {0}")]
    Pipeline(#[from] PipelineError),
    /// The GPU readback failed.
    #[cfg(feature = "gpu")]
    #[error("gpu readback: {0}")]
    Readback(#[from] GpuError),
    /// The projection is CPU-only: it has no GPU program to bind.
    #[cfg(feature = "gpu")]
    #[error("projection '{projection}' has no GPU program yet; construct the CPU executor instead")]
    NoGpuProgram {
        /// Name of the CPU-only projection.
        projection: &'static str,
    },
    /// Backend configuration is invalid.
    #[error("invalid stitch config: {0}")]
    InvalidConfig(String),
    /// A source plane is smaller than the configured frame size.
    #[error("frame size mismatch: plane has {actual} bytes, need at least {expected}")]
    FrameSizeMismatch {
        /// Minimum required plane bytes.
        expected: usize,
        /// Actual supplied plane bytes.
        actual: usize,
    },
}

/// Pluggable stitch backend driving [`Executor::Custom`] inside [`crate::Session`].
///
/// Implement the seven required methods to provide a custom hardware, ISP, or
/// vendor-specific warp backend while reusing [`crate::Session`] orchestration
/// (pose resolution, coverage clamping, detection/tracking/panning, lookahead,
/// sink fan-out, and telemetry). Optional capabilities default to minimal
/// identity/unsupported implementations so small backends stay concise.
pub trait CustomExecutor: Any + Send {
    /// Short backend name for logs and diagnostics.
    fn name(&self) -> &'static str;

    /// Active calibration document.
    fn calibration(&self) -> &Calibration;

    /// Output viewport dimensions.
    fn viewport_size(&self) -> &ViewportSize;

    /// Physical-stream-to-logical-camera layout configured on this backend.
    fn stream_layout(&self) -> &StreamLayout;

    /// Resize the output viewport to the exact requested `(width, height)`, returning `true` if accepted.
    ///
    /// Returning `true` must update [`Self::viewport_size`] to `(width, height)`.
    fn resize(&mut self, width: u32, height: u32) -> bool;

    /// Apply a validated live calibration update.
    fn apply_calibration(&mut self, calibration: Calibration);

    /// Render one frame set at `pose` directly into a validated [`DeliveryTarget`].
    ///
    /// Host targets may carry row-strided planes (`HostOutputPlanesMut`); Linux DMA-BUF
    /// targets (`DeliveryTarget::DmaBuf`) are supplied only when
    /// `Self::accepts_dmabuf_output` returns `true`. When a session mixes DMA-BUF sinks
    /// with host sinks (or attaches multiple DMA-BUF sinks), the session invokes this method
    /// once per DMA-BUF sink plus once for shared host delivery on the same `(frames, pose)`.
    fn render_delivery_into(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
        dims: (u32, u32),
        color: YuvColor,
        target: DeliveryTarget<'_>,
    ) -> Result<(), StitchError>;

    /// Output dimensions `(width, height)` in pixels.
    fn output_dims(&self) -> (u32, u32) {
        let vp = self.viewport_size();
        (vp.width, vp.height)
    }

    /// Stitch one NV12 frame set to tightly packed RGBA at the configured output size.
    fn stitch(
        &mut self,
        _planes: &[Nv12Planes<'_>],
        _pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        Err(StitchError::InvalidConfig(format!(
            "custom executor '{}' does not support RGBA stitch()",
            self.name()
        )))
    }

    /// Stitch one [`FrameSet`] to tightly packed RGBA at the configured output size.
    fn stitch_frame_set(
        &mut self,
        frames: &FrameSet,
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        match frames {
            FrameSet::Nv12(cams) => {
                let planes: Vec<Nv12Planes<'_>> = cams.iter().map(|c| c.as_planes()).collect();
                self.stitch(&planes, pose)
            }
            _ => Err(StitchError::InvalidConfig(format!(
                "custom executor '{}' does not support this FrameSet in stitch_frame_set()",
                self.name()
            ))),
        }
    }

    /// Whether this backend accepts native resident frames (`FrameSet::Native` and
    /// `FrameSource::is_gpu_resident()`) directly in [`Self::render_delivery_into`].
    fn accepts_native_frames(&self) -> bool {
        false
    }

    /// Whether this backend can render directly into sink-owned Linux DMA-BUF
    /// output surfaces ([`DeliveryTarget::DmaBuf`]).
    #[cfg(target_os = "linux")]
    fn accepts_dmabuf_output(&self) -> bool {
        false
    }

    /// Baseline 4:2:0 delivery contract (`Nv12` or `P010`) used for alignment and sink validation.
    fn delivery_format(&self) -> DeliveryFormat {
        DeliveryFormat::Nv12
    }

    /// Active source YUV matrix, range, sample storage, and colourimetry.
    fn source_color(&self) -> YuvColor {
        YuvColor::default()
    }

    /// Update source YUV matrix, range, sample storage, and colourimetry.
    fn set_source_color(&mut self, _color: YuvColor) {}

    /// Active output colour transfer mode.
    fn output_color_mode(&self) -> OutputColorMode {
        OutputColorMode::Passthrough
    }

    /// Update output colour transfer mode.
    fn set_output_color_mode(&mut self, _mode: OutputColorMode) {}

    /// Active single-pass linear color grade (`ColorGrade::IDENTITY` = disabled).
    fn color_grade(&self) -> ColorGrade {
        ColorGrade::IDENTITY
    }

    /// Configure a fixed single-pass linear color grade.
    fn set_color_grade(&mut self, grade: ColorGrade) -> Result<(), StitchError> {
        if grade.is_identity() {
            Ok(())
        } else {
            Err(StitchError::InvalidConfig(format!(
                "custom executor '{}' does not support color grading",
                self.name()
            )))
        }
    }

    /// Active single-pass linear color grading mode.
    fn color_grade_mode(&self) -> ColorGradeMode {
        ColorGradeMode::Static(ColorGrade::IDENTITY)
    }

    /// Configure single-pass linear color grading mode.
    fn set_color_grade_mode(&mut self, mode: ColorGradeMode) -> Result<(), StitchError> {
        match mode {
            ColorGradeMode::Static(grade) if grade.is_identity() => Ok(()),
            _ => Err(StitchError::InvalidConfig(format!(
                "custom executor '{}' does not support color grading",
                self.name()
            ))),
        }
    }

    /// Reset temporal state for adaptive color grading and dynamic color matching.
    fn reset_temporal_color(&mut self) {}

    /// Active dynamic inter-camera color matching mode.
    fn color_match_mode(&self) -> ColorMatchMode {
        ColorMatchMode::Off
    }

    /// Enable or disable dynamic inter-camera exposure and color matching.
    fn set_color_match_mode(&mut self, _mode: ColorMatchMode) {}

    /// Active clockwise camera rotations in degrees (`0`, `90`, `180`, `270`).
    fn camera_rotations(&self) -> Vec<i32> {
        vec![0; self.stream_layout().stream_count()]
    }

    /// Configure clockwise camera rotations (`0`, `90`, `180`, `270` degrees).
    fn set_camera_rotations(&mut self, rotations: &[i32]) -> Result<(), StitchError> {
        let expected = self.stream_layout().stream_count();
        if rotations.len() == expected && rotations.iter().all(|&r| r == 0) {
            Ok(())
        } else {
            Err(StitchError::InvalidConfig(format!(
                "custom executor '{}' does not support non-zero camera rotations (expected {expected} zero entries, got {rotations:?})",
                self.name()
            )))
        }
    }

    /// Toggle the seam debug overlay line.
    fn set_show_seam_line(&mut self, _show: bool) {}

    /// Override the output projection chart (`Panini` / `Equirectangular` / `Cylinder`).
    fn set_output_chart_override(
        &mut self,
        chart: Option<SphericalMap>,
    ) -> Result<(), StitchError> {
        if chart.is_none() {
            Ok(())
        } else {
            Err(StitchError::InvalidConfig(format!(
                "custom executor '{}' does not support output chart overrides",
                self.name()
            )))
        }
    }

    /// Whether a static non-perspective output chart override is active.
    fn has_output_chart_override(&self) -> bool {
        false
    }
}

impl dyn CustomExecutor {
    /// Downcast a shared custom executor trait object to concrete type `T`.
    pub fn downcast_ref<T: CustomExecutor>(&self) -> Option<&T> {
        (self as &dyn Any).downcast_ref::<T>()
    }

    /// Downcast a mutable custom executor trait object to concrete type `T`.
    pub fn downcast_mut<T: CustomExecutor>(&mut self) -> Option<&mut T> {
        (self as &mut dyn Any).downcast_mut::<T>()
    }
}

/// Stitch backend dispatch: CPU software gather, unified GPU wgpu pipeline, or custom backend.
pub enum Executor {
    /// Pure-Rust software stitch (always available, wgpu-free).
    Cpu(Box<CpuExecutor>),
    /// Unified wgpu backend (pipelines, uploads, native staging, delivery, preview).
    #[cfg(feature = "gpu")]
    Gpu(Box<GpuExecutor>),
    /// Pluggable external stitch backend implementing [`CustomExecutor`].
    Custom(Box<dyn CustomExecutor>),
}

impl Executor {
    /// Stitch one NV12 frame set to tightly packed RGBA at the configured output size.
    pub fn stitch(
        &mut self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        match self {
            Self::Cpu(c) => c.stitch(planes, pose),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.stitch(planes, pose),
            Self::Custom(c) => c.stitch(planes, pose),
        }
    }

    /// Output dimensions `(width, height)` in pixels.
    pub fn output_dims(&self) -> (u32, u32) {
        match self {
            Self::Cpu(c) => c.output_dims(),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.output_dims(),
            Self::Custom(c) => c.output_dims(),
        }
    }

    /// Short backend name for logs and diagnostics.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Cpu(c) => c.name(),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.name(),
            Self::Custom(c) => c.name(),
        }
    }

    /// The CPU backend when active.
    pub fn cpu(&self) -> Option<&CpuExecutor> {
        match self {
            Self::Cpu(c) => Some(c),
            #[cfg(feature = "gpu")]
            Self::Gpu(_) => None,
            Self::Custom(_) => None,
        }
    }

    /// Mutable [`Self::cpu`].
    pub fn cpu_mut(&mut self) -> Option<&mut CpuExecutor> {
        match self {
            Self::Cpu(c) => Some(c),
            #[cfg(feature = "gpu")]
            Self::Gpu(_) => None,
            Self::Custom(_) => None,
        }
    }

    /// The GPU backend when active.
    #[cfg(feature = "gpu")]
    pub fn gpu(&self) -> Option<&GpuExecutor> {
        match self {
            Self::Gpu(g) => Some(g),
            Self::Cpu(_) | Self::Custom(_) => None,
        }
    }

    /// Mutable [`Self::gpu`].
    #[cfg(feature = "gpu")]
    pub fn gpu_mut(&mut self) -> Option<&mut GpuExecutor> {
        match self {
            Self::Gpu(g) => Some(g),
            Self::Cpu(_) | Self::Custom(_) => None,
        }
    }

    /// The custom backend when active.
    pub fn custom(&self) -> Option<&dyn CustomExecutor> {
        match self {
            Self::Custom(c) => Some(c.as_ref()),
            Self::Cpu(_) => None,
            #[cfg(feature = "gpu")]
            Self::Gpu(_) => None,
        }
    }

    /// Mutable [`Self::custom`].
    pub fn custom_mut(&mut self) -> Option<&mut dyn CustomExecutor> {
        match self {
            Self::Custom(c) => Some(c.as_mut()),
            Self::Cpu(_) => None,
            #[cfg(feature = "gpu")]
            Self::Gpu(_) => None,
        }
    }

    pub(crate) fn delivery_format(&self) -> DeliveryFormat {
        match self {
            Self::Cpu(_) => DeliveryFormat::Nv12,
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.delivery_format(),
            Self::Custom(c) => c.delivery_format(),
        }
    }

    pub(crate) fn accepts_native_frames(&self) -> bool {
        match self {
            Self::Cpu(_) => false,
            #[cfg(feature = "gpu")]
            Self::Gpu(_) => true,
            Self::Custom(c) => c.accepts_native_frames(),
        }
    }

    pub(crate) fn accepts_dmabuf_output(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            match self {
                Self::Custom(c) => c.accepts_dmabuf_output(),
                Self::Cpu(_) => false,
                #[cfg(feature = "gpu")]
                Self::Gpu(_) => false,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Active calibration document.
    pub fn calibration(&self) -> &Calibration {
        match self {
            Self::Cpu(c) => &c.calib,
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => &g.calibration,
            Self::Custom(c) => c.calibration(),
        }
    }

    /// Output viewport dimensions.
    pub fn viewport_size(&self) -> &ViewportSize {
        match self {
            Self::Cpu(c) => &c.viewport_size,
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => &g.viewport_size,
            Self::Custom(c) => c.viewport_size(),
        }
    }

    pub(crate) fn projection(&self) -> &Projection {
        &self.calibration().projection
    }

    /// Physical-stream-to-logical-camera layout configured on this backend.
    pub fn stream_layout(&self) -> &StreamLayout {
        match self {
            Self::Cpu(c) => &c.stream_layout,
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => &g.stream_layout,
            Self::Custom(c) => c.stream_layout(),
        }
    }

    /// Physical stream frame dimensions `(width, height)`.
    pub fn source_sizes(&self) -> &[(u32, u32)] {
        &self.stream_layout().stream_sizes
    }

    /// Resize the output viewport, returning the accepted `(width, height)` or `None` if rejected.
    pub fn resize(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        match self {
            Self::Cpu(c) => {
                if width == 0 || height == 0 {
                    log::warn!("resize({width}, {height}) ignored: dimensions must be non-zero");
                    return None;
                }
                c.viewport_size = ViewportSize { width, height };
                Some((width, height))
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.resize(width, height),
            Self::Custom(c) => {
                let prev = c.viewport_size().clone();
                let accepted = c.resize(width, height);
                let current = c.viewport_size().clone();
                if accepted && current.width == width && current.height == height {
                    Some((width, height))
                } else {
                    if current != prev {
                        log::warn!(
                            "Custom executor '{}' mutated viewport_size() to {}x{} during resize({width}, {height}) (accepted={accepted}); restoring {}x{}",
                            c.name(),
                            current.width,
                            current.height,
                            prev.width,
                            prev.height
                        );
                        let _ = c.resize(prev.width, prev.height);
                    }
                    None
                }
            }
        }
    }

    /// Whether source YUV uses full-range (0-255) quantization.
    pub fn set_full_range(&mut self, full_range: bool) {
        let mut color = self.source_color();
        color.full_range = full_range;
        self.set_source_color(color);
    }

    pub(crate) fn set_source_color(&mut self, color: YuvColor) {
        match self {
            Self::Cpu(c) => c.set_source_color(color),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.set_source_color(color),
            Self::Custom(c) => c.set_source_color(color),
        }
    }

    pub(crate) fn source_color(&self) -> YuvColor {
        match self {
            Self::Cpu(c) => c.color,
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.color,
            Self::Custom(c) => c.source_color(),
        }
    }

    pub(crate) fn set_output_color_mode(&mut self, mode: OutputColorMode) {
        match self {
            Self::Cpu(c) => c.set_output_color_mode(mode),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.set_output_color_mode(mode),
            Self::Custom(c) => c.set_output_color_mode(mode),
        }
    }

    pub(crate) fn output_color_mode(&self) -> OutputColorMode {
        match self {
            Self::Cpu(c) => c.output_color_mode,
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.output_color_mode,
            Self::Custom(c) => c.output_color_mode(),
        }
    }

    /// Active single-pass linear color grade (`ColorGrade::IDENTITY` = disabled).
    ///
    /// In [`ColorGradeMode::Auto`], returns the most recently adapted grade.
    pub fn color_grade(&self) -> ColorGrade {
        match self {
            Self::Cpu(c) => c.color_grade(),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.color_grade(),
            Self::Custom(c) => c.color_grade(),
        }
    }

    /// Configure a fixed single-pass linear color grade (validated before applying).
    pub fn set_color_grade(&mut self, grade: ColorGrade) -> Result<(), StitchError> {
        match self {
            Self::Cpu(c) => c.set_color_grade(grade),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.set_color_grade(grade).map_err(StitchError::from),
            Self::Custom(c) => c.set_color_grade(grade),
        }
    }

    /// Active single-pass linear color grading mode (`Static` or `Auto`).
    pub fn color_grade_mode(&self) -> ColorGradeMode {
        match self {
            Self::Cpu(c) => c.color_grade_mode(),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.color_grade_mode(),
            Self::Custom(c) => c.color_grade_mode(),
        }
    }

    /// Configure single-pass linear color grading mode (`Static` or `Auto`).
    pub fn set_color_grade_mode(&mut self, mode: ColorGradeMode) -> Result<(), StitchError> {
        match self {
            Self::Cpu(c) => c.set_color_grade_mode(mode),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.set_color_grade_mode(mode).map_err(StitchError::from),
            Self::Custom(c) => c.set_color_grade_mode(mode),
        }
    }

    /// Reset temporal state for both adaptive color grading and dynamic color matching.
    pub fn reset_temporal_color(&mut self) {
        match self {
            Self::Cpu(c) => c.reset_temporal_color(),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.reset_temporal_color(),
            Self::Custom(c) => c.reset_temporal_color(),
        }
    }

    /// Active dynamic inter-camera color matching mode (`Off` or `Auto`).
    pub fn color_match_mode(&self) -> ColorMatchMode {
        match self {
            Self::Cpu(c) => c.color_match_mode(),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.color_match_mode(),
            Self::Custom(c) => c.color_match_mode(),
        }
    }

    /// Enable or disable dynamic inter-camera exposure and color matching.
    pub fn set_color_match_mode(&mut self, mode: ColorMatchMode) {
        match self {
            Self::Cpu(c) => c.set_color_match_mode(mode),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.set_color_match_mode(mode),
            Self::Custom(c) => c.set_color_match_mode(mode),
        }
    }

    /// Configure clockwise camera rotations (`0`, `90`, `180`, `270` degrees).
    pub fn set_camera_rotations(&mut self, rotations: &[i32]) -> Result<(), StitchError> {
        match self {
            Self::Cpu(c) => c.set_camera_rotations(rotations),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.set_camera_rotations(rotations).map_err(StitchError::from),
            Self::Custom(c) => c.set_camera_rotations(rotations),
        }
    }

    pub(crate) fn camera_rotations(&self) -> Vec<i32> {
        match self {
            Self::Cpu(c) => c.camera_rotations(),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.camera_rotations(),
            Self::Custom(c) => c.camera_rotations(),
        }
    }

    /// Toggle the seam debug overlay line (GPU or custom backends; no-op on CPU).
    pub fn set_show_seam_line(&mut self, show: bool) {
        match self {
            Self::Cpu(_) => {
                let _ = show;
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.show_seam_line = show,
            Self::Custom(c) => c.set_show_seam_line(show),
        }
    }

    /// Override the output projection chart (`Panini` / `Equirectangular` / `Cylinder`).
    pub fn set_output_chart_override(
        &mut self,
        chart: Option<SphericalMap>,
    ) -> Result<(), StitchError> {
        match self {
            Self::Cpu(c) => c.set_output_chart_override(chart),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g
                .set_output_chart_override(chart)
                .map_err(StitchError::from),
            Self::Custom(c) => c.set_output_chart_override(chart),
        }
    }

    pub(crate) fn has_output_chart_override(&self) -> bool {
        match self {
            Self::Cpu(c) => c.has_output_chart_override(),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.has_output_chart_override(),
            Self::Custom(c) => c.has_output_chart_override(),
        }
    }

    pub(crate) fn apply_calibration(&mut self, calibration: Calibration) {
        match self {
            Self::Cpu(c) => c.apply_calibration(calibration),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.apply_calibration(calibration),
            Self::Custom(c) => c.apply_calibration(calibration),
        }
    }
}

/// How one projection surface composites over earlier covered surfaces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BlendRule {
    /// Fully replaces whatever is underneath wherever this surface covers.
    Opaque,
    /// Direct sequential blend factor carried in [`SurfaceUv::edge`] (`[0, 1]`).
    Weight,
}

impl BlendRule {
    /// Nominal blend factor for a covered pixel composited over an earlier surface.
    pub fn alpha(&self, edge: f64) -> f64 {
        match *self {
            Self::Opaque => 1.0,
            Self::Weight => edge.clamp(0.0, 1.0),
        }
    }
    /// Effective blend factor in surface order.
    pub fn composite_alpha(&self, edge: f64, _has_base: bool) -> f64 {
        self.alpha(edge)
    }
}

/// A source-camera sample location produced by a [`SurfaceMap`].
#[derive(Debug, Clone, Copy)]
pub struct SurfaceUv {
    /// Normalised camera UV in `[0, 1]`.
    pub u: f64,
    /// Normalised camera UV in `[0, 1]`.
    pub v: f64,
    /// Seam coordinate used by the compositor's blend rule.
    pub edge: f64,
}

/// The projection seam: a per-output-pixel inverse map for one source surface.
pub trait SurfaceMap: Send + Sync {
    /// Map a view-plane point in normalized device coordinates to source-camera UV.
    fn sample_uv(&self, ndc: [f64; 2]) -> Option<SurfaceUv>;
}

#[cfg(test)]
pub(crate) mod test_support {
    #![cfg_attr(not(feature = "gpu"), allow(dead_code))]

    use crate::calibration::{Calibration, Framing, Lens};
    use crate::geometry::RenderPose;
    #[cfg(feature = "gpu")]
    use crate::gpu::{GpuContext, GpuError};
    use crate::projection::CameraRig;
    use crate::render::viewport::ViewportSize;

    pub fn vp(width: u32, height: u32) -> ViewportSize {
        ViewportSize { width, height }
    }
    pub fn rp(yaw: f32, pitch: f32, fov_degrees: f32) -> RenderPose {
        RenderPose {
            yaw,
            pitch,
            fov_degrees,
        }
    }

    pub fn calib(w: u32, h: u32) -> Calibration {
        let l = Lens::fisheye(
            w,
            h,
            w as f64 * 0.5,
            w as f64 * 0.5,
            w as f64 * 0.5,
            h as f64 * 0.5,
            [-0.02, 0.004, 0.0, 0.0],
        );
        Calibration::new(
            vec![l.clone(), l],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        )
    }

    #[cfg(feature = "gpu")]
    pub fn tex2d(
        gpu: &GpuContext,
        w: u32,
        h: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: w,
                height: h,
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

    #[cfg(feature = "gpu")]
    pub fn gpu_or_skip() -> Option<GpuContext> {
        static SHARED: std::sync::OnceLock<Result<GpuContext, GpuError>> =
            std::sync::OnceLock::new();
        gpu_result_or_skip(SHARED.get_or_init(GpuContext::new_blocking).clone())
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_with_test_limits(limits: wgpu::Limits) -> Option<GpuContext> {
        gpu_result_or_skip(gpu_or_skip()?.with_limits_blocking(limits))
    }

    #[cfg(feature = "gpu")]
    #[allow(dead_code)]
    pub fn gpu_dedicated_device() -> Option<GpuContext> {
        let shared = gpu_or_skip()?;
        gpu_result_or_skip(shared.with_limits_blocking(shared.device().limits()))
    }

    #[cfg(feature = "gpu")]
    pub fn gpu_result_or_skip(result: Result<GpuContext, GpuError>) -> Option<GpuContext> {
        match result {
            Ok(g) => Some(g),
            Err(GpuError::NoAdapter | GpuError::AdapterRequest(_)) => {
                assert!(
                    std::env::var("RECO_REQUIRE_GPU").is_err(),
                    "RECO_REQUIRE_GPU set but no GPU found"
                );
                None
            }
            Err(e) => panic!("gpu init: {e}"),
        }
    }

    pub struct Agreement {
        pub mean: f64,
        pub pct_over: f64,
        pub max: u32,
    }
    pub const DIVERGENCE_LSB: i32 = 16;

    impl Agreement {
        pub fn compare(reference: &[u8], candidate: &[u8]) -> Self {
            assert_eq!(reference.len(), candidate.len());
            let (mut sum, mut n, mut over, mut max) = (0i64, 0i64, 0i64, 0i32);
            for (r, c) in reference.chunks_exact(4).zip(candidate.chunks_exact(4)) {
                for k in 0..3 {
                    let d = (r[k] as i32 - c[k] as i32).abs();
                    sum += d as i64;
                    n += 1;
                    over += i64::from(d > DIVERGENCE_LSB);
                    max = max.max(d);
                }
            }
            Self {
                mean: sum as f64 / n as f64,
                pct_over: 100.0 * over as f64 / n as f64,
                max: max as u32,
            }
        }

        pub fn assert_default(&self, label: &str) {
            assert!(
                self.mean < 0.8 && self.pct_over < 0.05,
                "{label}: mean={:.3} >16={:.4}%",
                self.mean,
                self.pct_over
            );
        }
    }
}

#[cfg(test)]
mod tests {
    #![cfg_attr(not(feature = "gpu"), allow(dead_code))]

    #[cfg(feature = "gpu")]
    use super::test_support::{Agreement, gpu_or_skip};
    use super::test_support::{calib, rp, vp};
    use super::*;
    use crate::calibration::{Framing, Lens};
    use crate::projection::{CameraRig, Cylinder};
    #[cfg(feature = "gpu")]
    use crate::projection::{Equirectangular, Panini, RigCamera};
    #[cfg(feature = "gpu")]
    use crate::render::renderer::InputFormat;

    fn nv12<'a>(w: u32, y: &'a [u8], uv: &'a [u8]) -> Nv12Planes<'a> {
        Nv12Planes::packed(w, y, uv)
    }

    fn cpu_ex(
        cal: Calibration,
        v: ViewportSize,
        l: impl Into<StreamLayout>,
        fr: bool,
    ) -> CpuExecutor {
        CpuExecutor::new(cal, v, l, fr).unwrap()
    }

    #[cfg(feature = "gpu")]
    fn gpu_ex(
        gpu: &crate::gpu::GpuContext,
        cal: Calibration,
        v: ViewportSize,
        l: impl Into<StreamLayout>,
        fmt: InputFormat,
        fr: bool,
    ) -> GpuExecutor {
        let mut cfg = GpuExecutorConfig::new(cal, l, fmt);
        (cfg.viewport_size, cfg.full_range) = (v, fr);
        GpuExecutor::new(gpu.clone(), cfg).unwrap()
    }

    fn solid_nv12(w: u32, h: u32, y: u8) -> (Vec<u8>, Vec<u8>) {
        (
            vec![y; (w * h) as usize],
            vec![128u8; (w * (h / 2)) as usize],
        )
    }

    fn textured_nv12(w: u32, h: u32, phase: f64) -> (Vec<u8>, Vec<u8>) {
        let y = (0..h)
            .flat_map(|j| {
                (0..w).map(move |i| {
                    (128.0
                        + 80.0 * (i as f64 * 0.05 + phase).sin()
                        + 40.0 * (j as f64 * 0.04).cos())
                    .clamp(0.0, 255.0) as u8
                })
            })
            .collect();
        let mut uv = vec![128u8; (w * (h / 2)) as usize];
        for j in 0..h / 2 {
            for i in (0..w).step_by(2) {
                uv[(j * w + i) as usize] = (i * 255 / w) as u8;
                uv[(j * w + i + 1) as usize] = (j * 255 / (h / 2)) as u8;
            }
        }
        (y, uv)
    }

    fn line_grid_nv12(w: u32, h: u32, floor: u8) -> (Vec<u8>, Vec<u8>) {
        let y = (0..h)
            .flat_map(|py| {
                (0..w).map(move |px| {
                    if (px % 11) < 2 || (py % 13) < 2 {
                        245
                    } else if ((px + py) % 17) < 2 {
                        205
                    } else {
                        floor
                    }
                })
            })
            .collect();
        (y, vec![128u8; (w * (h / 2)) as usize])
    }

    fn eval_single_tap(
        maps: &[(Box<dyn SurfaceMap>, BlendRule)],
        ys: &[&[u8]],
        sz: &[(u32, u32)],
        ndc: [f64; 2],
    ) -> Option<f64> {
        let (mut val, mut cov) = (0.0, false);
        for (i, (map, rule)) in maps.iter().enumerate() {
            if let Some(s) = map.sample_uv(ndc) {
                let (w, h) = (sz[i].0 as usize, sz[i].1 as usize);
                let (fx, fy) = (
                    (s.u * w as f64 - 0.5).clamp(0.0, (w - 1) as f64),
                    (s.v * h as f64 - 0.5).clamp(0.0, (h - 1) as f64),
                );
                let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
                let (x1, y1, dx, dy) = (
                    (x0 + 1).min(w - 1),
                    (y0 + 1).min(h - 1),
                    fx - x0 as f64,
                    fy - y0 as f64,
                );
                let at = |x, r| f64::from(ys[i][r * w + x]);
                let c = (at(x0, y0) * (1.0 - dx) + at(x1, y0) * dx) * (1.0 - dy)
                    + (at(x0, y1) * (1.0 - dx) + at(x1, y1) * dx) * dy;
                val = if !cov {
                    cov = true;
                    c
                } else {
                    val + (c - val) * rule.alpha(s.edge)
                };
            }
        }
        cov.then_some(val)
    }

    fn mixed_aspect_cal() -> (Calibration, [(u32, u32); 2], RenderPose) {
        let l = Lens::fisheye(
            256,
            144,
            120.0,
            120.0,
            128.0,
            72.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let mut r = Lens::fisheye(
            256,
            192,
            120.0,
            120.0,
            125.0,
            93.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        r.correction = 0.85;
        let cal = Calibration::new(
            vec![l, r],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.15),
            Framing {
                yaw: 0.0,
                tilt: 0.12,
                roll: -0.08,
            },
        );
        (cal, [(256, 144), (256, 192)], rp(0.0, 0.0, 112.0))
    }

    fn lens_boundary_cal() -> (Calibration, [(u32, u32); 2], RenderPose) {
        let l = Lens::fisheye(256, 144, 240.0, 240.0, 80.0, 72.0, [0.15, 0.05, 0.0, 0.0]);
        let r = Lens::fisheye(
            256,
            144,
            120.0,
            120.0,
            128.0,
            72.0,
            [-0.02, 0.004, 0.0, 0.0],
        );
        let cal = Calibration::new(
            vec![l, r],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.15),
            Framing::default(),
        );
        (cal, [(256, 144); 2], rp(0.0, 0.0, 95.0))
    }

    #[test]
    fn cpu_backend_contract_determinism_and_clamped_poses_render_no_black_edges() {
        assert_eq!(
            (BlendRule::Opaque.alpha(-1.0), BlendRule::Weight.alpha(0.4)),
            (1.0, 0.4)
        );
        let (w, h) = (96u32, 54u32);
        let mut ex = cpu_ex(calib(w, h), vp(w, h), vec![(w, h); 2], false);
        assert_eq!((ex.output_dims(), ex.name()), ((w, h), "cpu"));
        let ((ly, luv), (ry, ruv)) = (textured_nv12(w, h, 0.0), textured_nv12(w, h, 1.0));
        let frames = [nv12(w, &ly, &luv), nv12(w, &ry, &ruv)];
        let a = ex.stitch(&frames, RenderPose::default()).unwrap();
        assert!(
            a == ex.stitch(&frames, RenderPose::default()).unwrap()
                && a.iter().skip(3).step_by(4).all(|&al| al == 255)
                && a.chunks_exact(4).any(|p| p[0] > 0)
        );
        assert!(matches!(
            ex.stitch(&[nv12(w, &[0; 10], &[0; 10]); 2], RenderPose::default()),
            Err(StitchError::FrameSizeMismatch { .. })
        ));

        let ((cw, ch), (ow, oh)) = ((256u32, 144u32), (192u32, 108u32));
        let (gy, guv) = solid_nv12(cw, ch, 128);
        let pl = [nv12(cw, &gy, &guv); 2];
        for (tilt, roll) in [(0.0, 0.0), (0.33, 0.12)] {
            let mut cal = calib(cw, ch);
            (cal.framing.tilt, cal.framing.roll) = (tilt, roll);
            let mut ex = cpu_ex(cal.clone(), vp(ow, oh), vec![(cw, ch); 2], false);
            let mut s = crate::session::Session::with_executor(Executor::Cpu(Box::new(cpu_ex(
                cal,
                vp(ow, oh),
                vec![(cw, ch); 2],
                false,
            ))));
            let fov = (s.prepare_coverage().unwrap() * 0.9).min(60.0);
            for (wy, wp) in [(0.0, 0.0), (-3.0, -1.5), (3.0, 1.5), (0.0, -1.5)] {
                let req = s
                    .calibration()
                    .world_to_render_pose(crate::geometry::WorldPose {
                        yaw: wy,
                        pitch: wp,
                        fov_degrees: fov,
                    });
                let p = s.constrain_render_pose(req, req).unwrap();
                assert_eq!(
                    ex.stitch(&pl, p)
                        .unwrap()
                        .chunks_exact(4)
                        .filter(|px| px[0] < 2 && px[1] < 2 && px[2] < 2)
                        .count(),
                    0
                );
            }
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_matches_gpu_across_regimes_formats_seam_and_oracle_self_test() {
        let Some(gpu) = gpu_or_skip() else { return };
        let (cw, ch) = (256u32, 144u32);
        let base = calib(cw, ch);
        let mut tilted = calib(cw, ch);
        tilted.framing = Framing {
            yaw: 0.3,
            tilt: 0.26,
            roll: 0.12,
        };
        let mut off_corr = calib(cw, ch);
        off_corr.lenses.iter_mut().for_each(|l| {
            l.cx = cw as f64 * 0.62;
            l.correction = 0.5;
        });
        let mut mixed_rot = calib(cw, ch);
        mixed_rot.framing = Framing {
            yaw: 0.0,
            tilt: 0.26,
            roll: -0.12,
        };
        mixed_rot.lenses[0] = mixed_rot.lenses[0].rescaled(cw, 192).unwrap();
        mixed_rot.lenses[0].correction = 0.0;
        let rig = mixed_rot.projection.camera_rig_mut().unwrap();
        rig.cameras[0].rotation = [0.12, rig.cameras[0].rotation[1], 0.10];
        rig.cameras[1].rotation = [-0.06, rig.cameras[1].rotation[1], 0.08];

        let ((ly, luv), (ry, ruv)) = (textured_nv12(cw, ch, 0.0), textured_nv12(cw, ch, 1.3));
        let planes = [nv12(cw, &ly, &luv), nv12(cw, &ry, &ruv)];
        for (label, cal, v, p, fr) in [
            (
                "tilt+roll+pan",
                tilted,
                vp(192, 108),
                rp(0.6, -0.05, 75.0),
                false,
            ),
            (
                "off-cx+corr+4:3",
                off_corr,
                vp(144, 108),
                rp(0.2, 0.0, 75.0),
                true,
            ),
            (
                "mixed-rot+corr0",
                mixed_rot,
                vp(192, 108),
                rp(-0.6, 0.12, 95.0),
                false,
            ),
            (
                "fov-160",
                base.clone(),
                vp(192, 108),
                rp(0.0, 0.0, 160.0),
                false,
            ),
        ] {
            let g = gpu_ex(
                &gpu,
                cal.clone(),
                v.clone(),
                vec![(cw, ch); 2],
                InputFormat::Nv12,
                fr,
            )
            .stitch(&planes, p)
            .unwrap();
            let c = cpu_ex(cal, v, vec![(cw, ch); 2], fr)
                .stitch_nv12(&planes, p)
                .unwrap();
            Agreement::compare(&g, &c).assert_default(label);
        }

        let cpu = cpu_ex(base.clone(), vp(192, 108), vec![(cw, ch); 2], false);
        let mut g_exec = gpu_ex(
            &gpu,
            base.clone(),
            vp(192, 108),
            vec![(cw, ch); 2],
            InputFormat::Nv12,
            false,
        );
        let probe = rp(0.05, -0.03, 75.0);
        let (gm, cm) = (
            g_exec.stitch(&planes, rp(0.0, 0.0, 140.0)).unwrap(),
            cpu.stitch_nv12(&planes, rp(0.0, 0.0, 140.0)).unwrap(),
        );
        let gblk = gm
            .chunks_exact(4)
            .filter(|p| p[0] == 0 && p[1] == 0 && p[2] == 0)
            .count();
        let leak = gm
            .chunks_exact(4)
            .zip(cm.chunks_exact(4))
            .filter(|(g, c)| {
                g[0] == 0 && g[1] == 0 && g[2] == 0 && (c[0] > 8 || c[1] > 8 || c[2] > 8)
            })
            .count();
        assert!(gblk > 0 && (100.0 * leak as f64 / gblk as f64) < 1.0);
        let pert = cpu
            .stitch_nv12(
                &planes,
                RenderPose {
                    yaw: probe.yaw + 0.01,
                    ..probe
                },
            )
            .unwrap();
        assert!(Agreement::compare(&g_exec.stitch(&planes, probe).unwrap(), &pert).mean > 0.8);

        let yuv_frames: Vec<_> = [(&ly, &luv), (&ry, &ruv)]
            .into_iter()
            .map(|(y, uv)| {
                std::sync::Arc::new(crate::source::Yuv420pData {
                    size: (cw, ch),
                    y: y.clone(),
                    u: uv.iter().step_by(2).copied().collect(),
                    v: uv.iter().skip(1).step_by(2).copied().collect(),
                })
            })
            .collect();
        let yuv_planes: Vec<_> = yuv_frames.iter().map(|f| f.as_planes()).collect();
        let cpu_yuv = cpu.stitch_yuv(&yuv_planes, probe).unwrap();
        let mut gpu_yuv = gpu_ex(
            &gpu,
            base.clone(),
            vp(192, 108),
            vec![(cw, ch); 2],
            InputFormat::Yuv420p,
            false,
        );
        let cmd = gpu_yuv
            .render_frame_set(&crate::source::FrameSet::Yuv420p(yuv_frames), probe)
            .unwrap();
        let g_yuv =
            crate::gpu::readback_rgba_sync(&gpu_yuv.gpu, gpu_yuv.render_target(), Some(cmd))
                .unwrap();
        Agreement::compare(&g_yuv, &cpu_yuv).assert_default("yuv420p");

        let mut cpu_e = Executor::Cpu(Box::new(cpu_ex(
            base.clone(),
            vp(160, 90),
            vec![(cw, ch); 2],
            false,
        )));
        let mut gpu_e = Executor::Gpu(Box::new(gpu_ex(
            &gpu,
            base.clone(),
            vp(160, 90),
            vec![(cw, ch); 2],
            InputFormat::Nv12,
            false,
        )));
        let sp = rp(0.0, 0.0, 65.0);
        let zero_gpu = gpu_e.stitch(&planes, sp).unwrap();
        for (bw, off) in [(0.08f32, -0.18f64), (0.0, 0.15), (0.0, 0.0)] {
            let mut shifted = base.clone();
            let rig = shifted.projection.camera_rig_mut().unwrap();
            (rig.blend_width_rad, rig.cameras[0].seam_bias_rad) = (bw, off);
            cpu_e.apply_calibration(shifted.clone());
            gpu_e.apply_calibration(shifted);
            let (c, g) = (
                cpu_e.stitch(&planes, sp).unwrap(),
                gpu_e.stitch(&planes, sp).unwrap(),
            );
            Agreement::compare(&g, &c).assert_default("seam");
            if off.abs() > 0.01 {
                assert_ne!(g, zero_gpu);
            }
        }
        gpu_e.set_show_seam_line(true);
        assert!(
            gpu_e
                .stitch(&planes, sp)
                .unwrap()
                .chunks_exact(4)
                .any(|px| px[0] >= 240 && px[1] <= 55 && px[2] <= 55)
        );
        gpu_e.set_show_seam_line(false);
        Agreement::compare(
            &gpu_e.stitch(&planes, sp).unwrap(),
            &cpu_e.stitch(&planes, sp).unwrap(),
        )
        .assert_default("seam-off");
    }

    #[test]
    fn white_sources_and_overlap_blending_agree_across_boundaries() {
        let v = vp(240, 135);
        let base = mixed_aspect_cal();
        let mut hard = base.clone();
        hard.0.projection.camera_rig_mut().unwrap().blend_width_rad = 0.0;
        for (label, (cal, sizes, p), luma) in [
            ("white-feather", base.clone(), (255u8, 255u8)),
            ("white-hard", hard, (255, 255)),
            ("white-lens", lens_boundary_cal(), (255, 255)),
            ("overlap-mixed", base, (40, 240)),
            ("overlap-lens", lens_boundary_cal(), (40, 240)),
        ] {
            let ((ly, luv), (ry, ruv)) = (
                solid_nv12(sizes[0].0, sizes[0].1, luma.0),
                solid_nv12(sizes[1].0, sizes[1].1, luma.1),
            );
            let planes = [nv12(sizes[0].0, &ly, &luv), nv12(sizes[1].0, &ry, &ruv)];
            let cpu = cpu_ex(cal.clone(), v.clone(), sizes.to_vec(), true)
                .stitch_nv12(&planes, p)
                .unwrap();
            #[cfg(feature = "gpu")]
            let gpu = gpu_or_skip().map(|g| {
                gpu_ex(
                    &g,
                    cal.clone(),
                    v.clone(),
                    sizes.to_vec(),
                    InputFormat::Nv12,
                    true,
                )
                .stitch(&planes, p)
                .unwrap()
            });
            let maps = cal.surface_maps(&v, p);
            let (mut overlap, mut right_only) = (0, 0);
            for py in 0..v.height {
                for px in 0..v.width {
                    let (off, ndc) = (((py * v.width + px) * 4) as usize, v.pixel_ndc(px, py));
                    let (m0, m1) = (maps[0].0.sample_uv(ndc), maps[1].0.sample_uv(ndc));
                    if luma == (255, 255) {
                        if m0.is_some() || m1.is_some() {
                            assert!(
                                cpu[off] >= 253 && cpu[off + 1] >= 253 && cpu[off + 2] >= 253,
                                "{label}"
                            );
                        }
                    } else if let (Some(_), Some(rs)) = (m0, m1) {
                        let a = maps[1].1.alpha(rs.edge);
                        if a > 0.0 && a < 1.0 {
                            let exp = (40.0 + 200.0 * a).round() as u8;
                            assert!(cpu[off].abs_diff(exp) <= 1);
                            #[cfg(feature = "gpu")]
                            if let Some(ref g) = gpu {
                                assert!(g[off].abs_diff(exp) <= 2);
                            }
                            overlap += 1;
                        }
                    } else if m0.is_none() && m1.is_some() {
                        assert!(cpu[off].abs_diff(240) <= 1);
                        right_only += 1;
                    }
                }
            }
            if luma != (255, 255) {
                assert!(right_only > 0 && (label != "overlap-mixed" || overlap > 0));
            }
            #[cfg(feature = "gpu")]
            if let Some(ref g) = gpu {
                Agreement::compare(g, &cpu).assert_default(label);
            }
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn all_inputs_x_outputs_cylinder_and_preview_match_cpu_and_gpu() {
        let Some(gpu) = gpu_or_skip() else { return };
        let (cw, ch) = (192u32, 108u32);
        let l = || Lens::fisheye(cw, ch, 96.0, 96.0, 96.0, 54.0, [-0.02, 0.004, 0.0, 0.0]);
        let charts = [
            ("persp", SphericalMap::Perspective(rp(0.08, -0.05, 75.0))),
            (
                "panini",
                SphericalMap::Panini(Panini {
                    d: 0.7,
                    axis_pitch: -0.2,
                    u_min: -1.0,
                    u_max: 1.2,
                    v_min: -0.7,
                    v_max: 0.4,
                }),
            ),
            (
                "equirect",
                SphericalMap::Equirectangular(Equirectangular {
                    lon_min: -1.2,
                    lon_max: 1.2,
                    lat_min: -0.6,
                    lat_max: 0.6,
                }),
            ),
            (
                "cylinder",
                SphericalMap::Cylinder(Cylinder::symmetric_deg(150.0, 70.0)),
            ),
        ];
        let cam_r = |r| RigCamera {
            rotation: r,
            ..Default::default()
        };
        let rig = |cams: Vec<RigCamera>| CameraRig {
            cameras: cams,
            blend_width_rad: 0.05,
        };
        let mono =
            |p: Projection| Calibration::new(vec![Lens::flat(cw, ch)], p, Framing::default());
        let inputs = [
            (
                "rig-1",
                Calibration::new(vec![l()], CameraRig::single(), Framing::default()),
            ),
            (
                "rig-2",
                Calibration::new(
                    vec![l(); 2],
                    CameraRig::dual_yaw(55.0_f64.to_radians(), 0.06),
                    Framing {
                        yaw: 0.04,
                        tilt: -0.06,
                        roll: 0.03,
                    },
                ),
            ),
            (
                "rig-3",
                Calibration::new(
                    vec![l(); 3],
                    rig([-0.7, 0.0, 0.7].map(|y| cam_r([0.0, y, 0.0])).into()),
                    Framing::default(),
                ),
            ),
            (
                "rig-4",
                Calibration::new(
                    vec![l(); 4],
                    rig([(0.22, -0.35), (0.22, 0.35), (-0.22, -0.35), (-0.22, 0.35)]
                        .map(|(x, y)| cam_r([x, y, 0.0]))
                        .into()),
                    Framing::default(),
                ),
            ),
            ("mono-panini", mono(Panini::default().into())),
            ("mono-eq", mono(Equirectangular::full_360().into())),
            (
                "mono-cyl",
                mono(Cylinder::symmetric_deg(180.0, 90.0).into()),
            ),
        ];
        let sources: Vec<_> = (0..4)
            .map(|i| textured_nv12(cw, ch, i as f64 * 0.9))
            .collect();
        for (in_name, cal) in inputs {
            let n = cal.projection.camera_count();
            let planes: Vec<_> = (0..n)
                .map(|i| nv12(cw, &sources[i].0, &sources[i].1))
                .collect();
            let cpu = cpu_ex(cal.clone(), vp(160, 90), vec![(cw, ch); n], false);
            let mut g_exec = gpu_ex(
                &gpu,
                cal,
                vp(160, 90),
                vec![(cw, ch); n],
                InputFormat::Nv12,
                false,
            );
            for (out_name, chart) in charts {
                Agreement::compare(
                    &g_exec.stitch_chart_nv12(&planes, chart).unwrap(),
                    &cpu.stitch_chart_nv12(&planes, chart).unwrap(),
                )
                .assert_default(&format!("{in_name}->{out_name}"));
            }
            if in_name == "mono-eq" {
                let seam = SphericalMap::Perspective(rp(std::f32::consts::PI, 0.0, 110.0));
                Agreement::compare(
                    &g_exec.stitch_chart_nv12(&planes, seam).unwrap(),
                    &cpu.stitch_chart_nv12(&planes, seam).unwrap(),
                )
                .assert_default("antimeridian");
            }
            if in_name == "mono-cyl" {
                assert!(
                    g_exec.stitch(&[], RenderPose::default()).is_err()
                        && g_exec
                            .stitch(&[planes[0], planes[0]], RenderPose::default())
                            .is_err()
                );
            }
        }
    }

    #[test]
    fn rgss_minification_shimmer_and_unminified_sharpness() {
        let ((cw, ch), v) = ((768u32, 432u32), vp(240, 135));
        let (gy, guv) = line_grid_nv12(cw, ch, 45);
        let pl = nv12(cw, &gy, &guv);
        let mono = Calibration::new(
            vec![Lens::flat(cw, ch)],
            Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        );
        for (label, cal, n) in [("stereo", calib(cw, ch), 2), ("cylinder", mono, 1)] {
            let p0 = rp(0.0, 0.0, 110.0);
            let pq = RenderPose {
                yaw: 0.25 * (110.0_f64.to_radians() / f64::from(v.height)) as f32,
                ..p0
            };
            let (ys, planes, sizes) = (vec![gy.as_slice(); n], vec![pl; n], vec![(cw, ch); n]);
            let area_ref = |p| {
                let (maps, dx, dy) = (
                    cal.surface_maps(&v, p),
                    2.0 / f64::from(v.width),
                    -2.0 / f64::from(v.height),
                );
                (0..v.height)
                    .flat_map(|py| (0..v.width).map(move |px| (px, py)))
                    .map(|(px, py)| {
                        let ndc = v.pixel_ndc(px, py);
                        eval_single_tap(&maps, &ys, &sizes, ndc).and_then(|single| {
                            let (mut sum, mut cnt) = (0.0, 0u32);
                            for sj in 0..4 {
                                for si in 0..4 {
                                    let (ox, oy) = (
                                        (f64::from(si) + 0.5) / 4.0 - 0.5,
                                        (f64::from(sj) + 0.5) / 4.0 - 0.5,
                                    );
                                    if let Some(val) = eval_single_tap(
                                        &maps,
                                        &ys,
                                        &sizes,
                                        [ndc[0] + ox * dx, ndc[1] + oy * dy],
                                    ) {
                                        sum += val;
                                        cnt += 1;
                                    }
                                }
                            }
                            (cnt == 16).then_some((sum / 16.0, single))
                        })
                    })
                    .collect::<Vec<_>>()
            };
            let (ref0, refq) = (area_ref(p0), area_ref(pq));
            let rms = |o0: &[u8], oq: &[u8]| {
                let (mut se, mut re, mut ss, mut rs, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0usize);
                for (i, (a, b)) in ref0.iter().zip(refq.iter()).enumerate() {
                    if let (Some((g0, b0)), Some((gq, bq))) = (a, b) {
                        let (v0, vq) = (f64::from(o0[i * 4]), f64::from(oq[i * 4]));
                        se += (b0 - g0).powi(2);
                        re += (v0 - g0).powi(2);
                        ss += ((bq - gq) - (b0 - g0)).powi(2);
                        rs += ((vq - gq) - (v0 - g0)).powi(2);
                        cnt += 1;
                    }
                }
                let f = cnt as f64;
                (
                    (se / f).sqrt(),
                    (re / f).sqrt(),
                    (ss / f).sqrt(),
                    (rs / f).sqrt(),
                    cnt,
                )
            };
            let cpu = cpu_ex(cal.clone(), v.clone(), sizes.clone(), true);
            let (bs, cr, bsh, csh, cnt) = rms(
                &cpu.stitch_nv12(&planes, p0).unwrap(),
                &cpu.stitch_nv12(&planes, pq).unwrap(),
            );
            assert!(
                cnt > 10_000 && bs > 20.0 && bsh > 25.0 && cr < bs * 0.4 && csh < bsh * 0.4,
                "{label} CPU"
            );
            #[cfg(feature = "gpu")]
            if let Some(gpu) = gpu_or_skip() {
                let mut g = gpu_ex(&gpu, cal, v.clone(), sizes, InputFormat::Nv12, true);
                let (_, gr, _, gsh, _) = rms(
                    &g.stitch(&planes, p0).unwrap(),
                    &g.stitch(&planes, pq).unwrap(),
                );
                assert!(gr < bs * 0.4 && gsh < bsh * 0.4, "{label} GPU");
            }
        }
        let cal = calib(256, 144);
        let cy: Vec<u8> = (0..144)
            .flat_map(|py| {
                (0..256).map(move |px| {
                    if ((px / 2) + (py / 2)) % 2 == 0 {
                        235
                    } else {
                        20
                    }
                })
            })
            .collect();
        let (cuv, p) = (vec![128u8; 256 * 72], rp(0.05, -0.02, 25.0));
        let cpu = cpu_ex(cal.clone(), vp(256, 144), vec![(256, 144); 2], true)
            .stitch_nv12(&[nv12(256, &cy, &cuv); 2], p)
            .unwrap();
        let maps = cal.surface_maps(&vp(256, 144), p);
        let mut exp = vec![0u8; cpu.len()];
        for py in 0..144 {
            for px in 0..256 {
                let off = ((py * 256 + px) * 4) as usize;
                if let Some(val) = eval_single_tap(
                    &maps,
                    &[&cy, &cy],
                    &[(256, 144); 2],
                    vp(256, 144).pixel_ndc(px, py),
                ) {
                    let b = val.round().clamp(0.0, 255.0) as u8;
                    exp[off..off + 4].copy_from_slice(&[b, b, b, 255]);
                    assert!(cpu[off].abs_diff(b) <= 1);
                } else {
                    exp[off + 3] = 255;
                }
            }
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = gpu_or_skip() {
            let g = gpu_ex(
                &gpu,
                cal,
                vp(256, 144),
                vec![(256, 144); 2],
                InputFormat::Nv12,
                true,
            )
            .stitch(&[nv12(256, &cy, &cuv); 2], p)
            .unwrap();
            Agreement::compare(&g, &exp).assert_default("unminified");
        }
    }

    /// Issue #453 + PR #532 + PR #628 (lavapipe f32 atan2 boundary precision).
    #[test]
    fn rgss_preserves_blend_boundaries_and_coverage_under_minification() {
        let v = vp(240, 135);
        let scale4 = |(mut cal, mut sizes, p): (Calibration, [(u32, u32); 2], RenderPose)| {
            for (l, sz) in cal.lenses.iter_mut().zip(sizes.iter_mut()) {
                *l = l.rescaled(l.width * 4, l.height * 4).unwrap();
                *sz = (sz.0 * 4, sz.1 * 4);
            }
            (cal, sizes, p)
        };
        for (label, (cal, sizes, p)) in [
            ("minified-mixed-aspect", scale4(mixed_aspect_cal())),
            ("minified-lens-boundary", scale4(lens_boundary_cal())),
        ] {
            let ((ly, luv), (ry, ruv)) = (
                line_grid_nv12(sizes[0].0, sizes[0].1, 170),
                line_grid_nv12(sizes[1].0, sizes[1].1, 195),
            );
            let planes = [nv12(sizes[0].0, &ly, &luv), nv12(sizes[1].0, &ry, &ruv)];
            let cpu = cpu_ex(cal.clone(), v.clone(), sizes.to_vec(), true)
                .stitch_nv12(&planes, p)
                .unwrap();
            let maps = cal.surface_maps(&v, p);
            for py in 0..v.height {
                for px in 0..v.width {
                    let ndc = v.pixel_ndc(px, py);
                    if maps[0].0.sample_uv(ndc).is_some() || maps[1].0.sample_uv(ndc).is_some() {
                        assert!(
                            cpu[((py * v.width + px) * 4) as usize] >= 165,
                            "{label} CPU bleed"
                        );
                    }
                }
            }
            #[cfg(feature = "gpu")]
            if let Some(gpu) = gpu_or_skip() {
                let g = gpu_ex(
                    &gpu,
                    cal,
                    v.clone(),
                    sizes.to_vec(),
                    InputFormat::Nv12,
                    true,
                )
                .stitch(&planes, p)
                .unwrap();
                let (mut edges, mut uncov, mut gpu_only) = (0usize, 0usize, 0usize);
                for py in 0..v.height {
                    for px in 0..v.width {
                        let (ndc, px_r) =
                            (v.pixel_ndc(px, py), g[((py * v.width + px) * 4) as usize]);
                        assert!(
                            px_r == 0 || px_r >= 165,
                            "{label} ({px},{py}) GPU darken {px_r}"
                        );
                        let (m0, m1) = (maps[0].0.sample_uv(ndc), maps[1].0.sample_uv(ndc));
                        let margin = [m0, m1]
                            .into_iter()
                            .flatten()
                            .map(|s| s.u.min(1.0 - s.u).min(s.v).min(1.0 - s.v))
                            .fold(f64::NEG_INFINITY, f64::max);
                        if margin >= 1e-4 {
                            assert!(px_r >= 165);
                            edges += usize::from(margin < 0.01);
                        } else if m0.is_none() && m1.is_none() {
                            if px_r == 0 {
                                uncov += 1;
                            } else {
                                gpu_only += 1;
                            }
                        }
                    }
                }
                assert!(edges > 100 && uncov > 1000 && gpu_only <= 16);
            }
        }
    }

    #[test]
    fn stacked_rig_180_rotation_tiled_mono_and_360_wrap_match_cpu_and_gpu() {
        let layout = StreamLayout::stacked_grid(128, 128, 1, 2, 1).unwrap();
        let cal = Calibration::new(
            vec![Lens::flat(128, 128)],
            Cylinder::symmetric_deg(360.0, 90.0),
            Framing::default(),
        );
        let mut yp = vec![0u8; 256 * 128];
        for py in 0..128 {
            for px in 0..128 {
                if !(24..104).contains(&px) {
                    yp[py * 256 + px] = 235;
                }
            }
        }
        let (uvp, p360) = (vec![128u8; 256 * 64], rp(std::f32::consts::PI, 0.0, 45.0));
        let pl = [nv12(256, &yp, &uvp)];
        let c = cpu_ex(cal.clone(), vp(64, 64), layout.clone(), true)
            .stitch_nv12(&pl, p360)
            .unwrap();
        assert!(c.chunks_exact(4).all(|px| px[0] >= 220));
        #[cfg(feature = "gpu")]
        if let Some(gpu) = gpu_or_skip() {
            let g = gpu_ex(&gpu, cal, vp(64, 64), layout, InputFormat::Nv12, true)
                .stitch_chart_nv12(&pl, SphericalMap::Perspective(p360))
                .unwrap();
            assert!(
                c.chunks_exact(4)
                    .zip(g.chunks_exact(4))
                    .all(|(cp, gp)| gp[0] >= 220 && cp[0].abs_diff(gp[0]) <= 8)
            );

            let (sw, sh, th) = (192u32, 216u32, 108u32);
            let lens = Lens::fisheye(sw, th, 110.0, 110.0, 96.0, 54.0, [-0.05, 0.01, 0.0, 0.0]);
            let rig = CameraRig {
                cameras: [-0.45, 0.45]
                    .map(|y| RigCamera {
                        rotation: RigCamera::rodrigues_from_angles(0.0, y, 0.0),
                        ..Default::default()
                    })
                    .into(),
                blend_width_rad: 0.03,
            };
            let cal = Calibration::new(vec![lens.clone(), lens], rig, Framing::default());
            let layout = StreamLayout::stacked_grid(sw, th, 2, 1, 2).unwrap();
            let up_y: Vec<u8> = (0..sh)
                .flat_map(|y| {
                    (0..sw).map(move |x| if y < th { 180 } else { 40 } + ((x * 40 / sw) as u8))
                })
                .collect();
            let up_uv: Vec<u8> = (0..sh / 2)
                .flat_map(|y| {
                    std::iter::repeat_n(
                        if y < sh / 4 { [90u8, 190] } else { [185, 85] },
                        (sw / 2) as usize,
                    )
                    .flatten()
                })
                .collect();
            let (raw_y, raw_uv): (Vec<u8>, Vec<u8>) = (
                up_y.iter().rev().copied().collect(),
                up_uv.chunks_exact(2).rev().flatten().copied().collect(),
            );
            let p = rp(0.0, 0.0, 65.0);
            let cr = cpu_ex(cal.clone(), vp(160, 90), layout.clone(), false)
                .stitch_nv12(&[nv12(sw, &up_y, &up_uv)], p)
                .unwrap();
            let mut ce = cpu_ex(cal.clone(), vp(160, 90), layout.clone(), false);
            ce.set_camera_rotations(&[180]).unwrap();
            assert_eq!(ce.stitch_nv12(&[nv12(sw, &raw_y, &raw_uv)], p).unwrap(), cr);
            assert!(ce.set_camera_rotations(&[90]).is_err());
            let mut ge = gpu_ex(&gpu, cal, vp(160, 90), layout, InputFormat::Nv12, false);
            ge.set_camera_rotations(&[180]).unwrap();
            let d = Agreement::compare(
                &ge.stitch_chart_nv12(&[nv12(sw, &raw_y, &raw_uv)], SphericalMap::Perspective(p))
                    .unwrap(),
                &cr,
            );
            assert!(d.mean < 3.0 && d.max <= 15 && ge.set_camera_rotations(&[90]).is_err());
            let stacked_nv12 = crate::source::FrameSet::Nv12(vec![std::sync::Arc::new(
                crate::source::Nv12Data::new((sw, sh), raw_y.clone(), raw_uv.clone()).unwrap(),
            )]);
            assert!(
                ge.prepare_preview_frame(stacked_nv12, Default::default(), &[90])
                    .is_err(),
                "packed preview must reject quarter-turn on non-square stacked stream"
            );

            let tl = StreamLayout {
                stream_sizes: vec![(256, 256)],
                cameras: vec![crate::source::CameraBinding {
                    stream: 0,
                    rect: Some(crate::source::TileRect::new(0, 128, 256, 128)),
                }],
            };
            let yt: Vec<u8> = (0..256u32)
                .flat_map(|y| {
                    (0..256u32).map(move |x| {
                        if y < 128 {
                            235
                        } else {
                            40 + ((x * 160) / 256) as u8
                        }
                    })
                })
                .collect();
            let uvt = vec![128u8; 256 * 128];
            let c = Calibration::new(
                vec![Lens::fisheye(256, 128, 128.0, 128.0, 128.0, 64.0, [0.0; 4])],
                Equirectangular {
                    lon_min: -std::f64::consts::PI,
                    lon_max: std::f64::consts::PI,
                    lat_min: -0.8,
                    lat_max: 0.8,
                },
                Framing::default(),
            );
            let (tp, tpl) = (
                rp(std::f32::consts::PI - 0.1, 0.0, 70.0),
                [nv12(256, &yt, &uvt)],
            );
            let d = Agreement::compare(
                &gpu_ex(
                    &gpu,
                    c.clone(),
                    vp(120, 80),
                    tl.clone(),
                    InputFormat::Nv12,
                    false,
                )
                .stitch_chart_nv12(&tpl, SphericalMap::Perspective(tp))
                .unwrap(),
                &cpu_ex(c, vp(120, 80), tl, false)
                    .stitch_nv12(&tpl, tp)
                    .unwrap(),
            );
            assert!(d.mean < 2.0 && d.max <= 12);
        }
    }

    #[test]
    fn four_way_rotations_non_square_asymmetric_quadrants_match_cpu_and_gpu() {
        // Non-square stored frame (96x64) with 4 distinct quadrant colors:
        // TL=Red, TR=Green, BL=Blue, BR=Yellow.
        const SW: u32 = 96;
        const SH: u32 = 64;
        const QUAD_YUV: [[u8; 3]; 4] = [
            [82, 90, 240],  // 0: Red (TL)
            [145, 54, 34],  // 1: Green (TR)
            [41, 240, 110], // 2: Blue (BL)
            [210, 16, 146], // 3: Yellow (BR)
        ];
        let quad_idx = |x: u32, y: u32| usize::from(x >= SW / 2) + 2 * usize::from(y >= SH / 2);
        let mut y_plane = vec![0u8; (SW * SH) as usize];
        let mut u_plane = vec![0u8; ((SW / 2) * (SH / 2)) as usize];
        let mut v_plane = vec![0u8; ((SW / 2) * (SH / 2)) as usize];
        let mut uv_plane = vec![0u8; (SW * (SH / 2)) as usize];
        for y in 0..SH {
            for x in 0..SW {
                y_plane[(y * SW + x) as usize] = QUAD_YUV[quad_idx(x, y)][0];
            }
        }
        for cy in 0..SH / 2 {
            for cx in 0..SW / 2 {
                let q = QUAD_YUV[quad_idx(cx * 2, cy * 2)];
                u_plane[(cy * (SW / 2) + cx) as usize] = q[1];
                v_plane[(cy * (SW / 2) + cx) as usize] = q[2];
                uv_plane[(cy * SW + cx * 2) as usize] = q[1];
                uv_plane[(cy * SW + cx * 2 + 1) as usize] = q[2];
            }
        }
        let mut p010_y: Vec<u16> = y_plane.iter().map(|&v| u16::from(v) << 8).collect();
        let mut p010_uv: Vec<u16> = uv_plane.iter().map(|&v| u16::from(v) << 8).collect();
        // Use exact MSB-aligned 10-bit codes (code << 6) matching hardware P010.
        for v in &mut p010_y {
            *v &= 0xFFC0;
        }
        for v in &mut p010_uv {
            *v &= 0xFFC0;
        }
        let conv = crate::render::color::YuvToRgb::new(YuvColor::default());
        let expected_rgb: [[u8; 3]; 4] = QUAD_YUV.map(|[yv, uv, vv]| {
            let rgb = conv.convert(
                f64::from(yv) / 255.0,
                f64::from(uv) / 255.0,
                f64::from(vv) / 255.0,
            );
            rgb.map(|c| (c * 255.0).round().clamp(0.0, 255.0) as u8)
        });

        // Expected quadrant colors (TL, TR, BL, BR) after clockwise display rotation.
        let expected_quads = [
            (0i32, [0usize, 1, 2, 3]),
            (90, [2, 0, 3, 1]),
            (180, [3, 2, 1, 0]),
            (270, [1, 3, 0, 2]),
        ];
        let cal = Calibration::new(
            vec![Lens::flat(SW, SH)],
            Cylinder::symmetric_deg(120.0, 90.0),
            Framing::default(),
        );
        let layout = StreamLayout::separate(vec![(SW, SH)]);
        let (ow, oh) = (80u32, 60u32);
        let pose = rp(0.0, 0.0, 60.0);
        let sample_quads = |img: &[u8]| -> [[u8; 3]; 4] {
            let pts = [
                (ow / 4, oh / 4),
                (3 * ow / 4, oh / 4),
                (ow / 4, 3 * oh / 4),
                (3 * ow / 4, 3 * oh / 4),
            ];
            pts.map(|(px, py)| {
                let i = ((py * ow + px) * 4) as usize;
                [img[i], img[i + 1], img[i + 2]]
            })
        };

        let mut cpu_outputs = Vec::new();
        for (rot, exp_order) in expected_quads {
            let mut ce = cpu_ex(cal.clone(), vp(ow, oh), layout.clone(), false);
            ce.set_camera_rotations(&[rot]).unwrap();
            let cpu_nv12 = ce
                .stitch_nv12(&[nv12(SW, &y_plane, &uv_plane)], pose)
                .unwrap();
            let cpu_yuv = ce
                .stitch_yuv(
                    &[crate::render::planes::Yuv420pPlanes {
                        y: &y_plane,
                        u: &u_plane,
                        v: &v_plane,
                    }],
                    pose,
                )
                .unwrap();
            let cpu_p010 = ce
                .stitch_p010(
                    &[crate::render::planes::P010Planes {
                        y: &p010_y,
                        uv: &p010_uv,
                    }],
                    pose,
                )
                .unwrap();
            assert_eq!(cpu_nv12, cpu_yuv, "CPU NV12 vs YUV420P mismatch at {rot}°");
            let max_p010 = cpu_nv12
                .iter()
                .zip(&cpu_p010)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            assert!(
                max_p010 <= 4,
                "CPU NV12 vs P010 mismatch at {rot}°: max={max_p010}"
            );

            let actual = sample_quads(&cpu_nv12);
            for (q, &exp_idx) in exp_order.iter().enumerate() {
                let exp = expected_rgb[exp_idx];
                assert!(
                    (0..3).all(|c| actual[q][c].abs_diff(exp[c]) <= 4),
                    "CPU {rot}° quadrant {q}: got {:?}, expected {:?}",
                    actual[q],
                    exp
                );
            }
            cpu_outputs.push(cpu_nv12);
        }
        for i in 0..cpu_outputs.len() {
            for j in (i + 1)..cpu_outputs.len() {
                assert_ne!(cpu_outputs[i], cpu_outputs[j]);
            }
        }

        #[cfg(feature = "gpu")]
        if let Some(gpu) = gpu_or_skip() {
            let nv12_frame = crate::source::FrameSet::Nv12(vec![std::sync::Arc::new(
                crate::source::Nv12Data::new((SW, SH), y_plane.clone(), uv_plane.clone()).unwrap(),
            )]);
            let yuv_frame = crate::source::FrameSet::Yuv420p(vec![std::sync::Arc::new(
                crate::source::Yuv420pData {
                    size: (SW, SH),
                    y: y_plane.clone(),
                    u: u_plane.clone(),
                    v: v_plane.clone(),
                },
            )]);
            let p010_frame =
                crate::source::FrameSet::P010(vec![std::sync::Arc::new(crate::source::P010Data {
                    size: (SW, SH),
                    y: p010_y.clone(),
                    uv: p010_uv.clone(),
                })]);
            let has_p010 = gpu
                .device()
                .features()
                .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
            let y_tex = crate::render::renderer::video_plane(
                gpu.device(),
                SW,
                SH,
                wgpu::TextureFormat::R8Unorm,
            );
            let uv_tex = crate::render::renderer::video_plane(
                gpu.device(),
                SW / 2,
                SH / 2,
                wgpu::TextureFormat::Rg8Unorm,
            );
            crate::render::renderer::write_video_plane(&gpu, &y_tex, &y_plane, SW);
            crate::render::renderer::write_video_plane(&gpu, &uv_tex, &uv_plane, SW);
            let y_view = y_tex.create_view(&Default::default());
            let uv_view = uv_tex.create_view(&Default::default());

            for ((rot, _), cpu_ref) in expected_quads.iter().zip(&cpu_outputs) {
                let mut ge_nv12 = gpu_ex(
                    &gpu,
                    cal.clone(),
                    vp(ow, oh),
                    layout.clone(),
                    InputFormat::Nv12,
                    false,
                );
                ge_nv12.set_camera_rotations(&[*rot]).unwrap();
                let cmd = ge_nv12.render_frame_set(&nv12_frame, pose).unwrap();
                let gpu_nv12 =
                    crate::gpu::readback_rgba_sync(&gpu, ge_nv12.render_target(), Some(cmd))
                        .unwrap();
                let d = Agreement::compare(&gpu_nv12, cpu_ref);
                assert!(
                    d.mean < 2.0 && d.max <= 10,
                    "GPU host NV12 vs CPU mismatch at {rot}°: mean={} max={}",
                    d.mean,
                    d.max
                );

                // GPU imported-view (zero-copy) path must match GPU host upload and CPU.
                let cmd_zc = ge_nv12
                    .render_imported_views(&[(&y_view, &uv_view)], pose)
                    .unwrap();
                let gpu_zc =
                    crate::gpu::readback_rgba_sync(&gpu, ge_nv12.render_target(), Some(cmd_zc))
                        .unwrap();
                assert_eq!(
                    gpu_zc, gpu_nv12,
                    "GPU zero-copy vs host NV12 mismatch at {rot}°"
                );
                let preview = ge_nv12
                    .prepare_preview_frame(
                        crate::source::FrameSet::Nv12(vec![std::sync::Arc::new(
                            crate::source::Nv12Data::new(
                                (SW, SH),
                                y_plane.clone(),
                                uv_plane.clone(),
                            )
                            .unwrap(),
                        )]),
                        Default::default(),
                        &[*rot],
                    )
                    .unwrap();
                let expected_disp = if matches!(*rot, 90 | 270) {
                    (SH, SW)
                } else {
                    (SW, SH)
                };
                assert_eq!(
                    preview.displayed_size(0),
                    Some(expected_disp),
                    "PreviewFrame::displayed_size mismatch at {rot}°"
                );

                let mut ge_yuv = gpu_ex(
                    &gpu,
                    cal.clone(),
                    vp(ow, oh),
                    layout.clone(),
                    InputFormat::Yuv420p,
                    false,
                );
                ge_yuv.set_camera_rotations(&[*rot]).unwrap();
                let cmd_yuv = ge_yuv.render_frame_set(&yuv_frame, pose).unwrap();
                let gpu_yuv =
                    crate::gpu::readback_rgba_sync(&gpu, ge_yuv.render_target(), Some(cmd_yuv))
                        .unwrap();
                let d_yuv = Agreement::compare(&gpu_yuv, cpu_ref);
                assert!(
                    d_yuv.mean < 2.0 && d_yuv.max <= 10,
                    "GPU host YUV420P vs CPU mismatch at {rot}°: mean={} max={}",
                    d_yuv.mean,
                    d_yuv.max
                );

                if has_p010 {
                    let mut ge_p010 = gpu_ex(
                        &gpu,
                        cal.clone(),
                        vp(ow, oh),
                        layout.clone(),
                        InputFormat::P010,
                        false,
                    );
                    ge_p010.set_camera_rotations(&[*rot]).unwrap();
                    let cmd_p010 = ge_p010.render_frame_set(&p010_frame, pose).unwrap();
                    let gpu_p010 = crate::gpu::readback_rgba_sync(
                        &gpu,
                        ge_p010.render_target(),
                        Some(cmd_p010),
                    )
                    .unwrap();
                    let d_p010 = Agreement::compare(&gpu_p010, cpu_ref);
                    assert!(
                        d_p010.mean < 2.0 && d_p010.max <= 10,
                        "GPU host P010 vs CPU mismatch at {rot}°: mean={} max={}",
                        d_p010.mean,
                        d_p010.max
                    );
                }
            }
        }
    }
}
