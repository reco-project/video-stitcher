//! CPU executor: validated calibration and synchronous software stitching.

use super::{StitchError, StitchExecutor};
use crate::calibration::Calibration;
use crate::geometry::RenderPose;
use crate::projection::SphericalMap;
use crate::render::planes::{Nv12Planes, Yuv420pPlanes};
use crate::render::viewport::ViewportSize;
use crate::stitch::cpu::stitch_rgba;

/// CPU software backend - pure Rust, no GPU. The portable / GPU-less path.
pub struct CpuExecutor {
    pub(crate) calib: Calibration,
    pub(crate) viewport_size: ViewportSize,
    pub(crate) stream_layout: crate::source::StreamLayout,
    pub(crate) color: crate::render::color::YuvColor,
    pub(crate) output_chart_override: Option<SphericalMap>,
}

impl CpuExecutor {
    /// Configure a CPU executor for a fixed stream layout and output
    /// viewport. Accepts either `Vec<(u32, u32)>` (separate 1:1 streams) or
    /// an explicit [`crate::source::StreamLayout`].
    pub fn new(
        calib: Calibration,
        viewport_size: ViewportSize,
        stream_layout: impl Into<crate::source::StreamLayout>,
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
        log::debug!(
            "CpuExecutor: projection '{}' from the calibration projection",
            calib.projection.name()
        );

        Ok(Self {
            calib,
            viewport_size,
            stream_layout,
            color: crate::render::color::YuvColor {
                full_range,
                ..Default::default()
            },
            output_chart_override: None,
        })
    }

    /// Override the output projection chart (`Panini` / `Equirectangular` / `Cylinder`) on CPU stitching.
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

    /// Stitch one NV12 frame set to RGBA at the configured output
    /// size. `&self` on purpose: the CPU stitch is stateless per call
    /// (the [`StitchExecutor`] trait's `&mut self` accommodates the
    /// GPU arm's readback ring).
    pub fn stitch_nv12(
        &self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        if let Some(chart) = self.output_chart_override {
            return self.stitch_chart_nv12(planes, chart);
        }
        stitch_rgba(
            planes,
            &self.stream_layout,
            &self.calib,
            &self.viewport_size,
            pose,
            self.color,
        )
    }

    /// Stitch one YUV420P frame set to RGBA at the configured output
    /// size. The CPU kernel is format-flexible per call (unlike the
    /// GPU pipeline, which fixes its input format at construction);
    /// the [`StitchExecutor`] trait covers the NV12 contract, this
    /// inherent entry covers planar YUV sources (file decode).
    pub fn stitch_yuv(
        &self,
        planes: &[Yuv420pPlanes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        if let Some(chart) = self.output_chart_override {
            return self.stitch_chart_yuv(planes, chart);
        }
        crate::stitch::cpu::stitch_rgba_yuv420p(
            planes,
            &self.stream_layout,
            &self.calib,
            &self.viewport_size,
            pose,
            self.color,
        )
    }

    /// Stitch one NV12 frame set to RGBA through any [`SphericalMap`](crate::projection::SphericalMap).
    pub(crate) fn stitch_chart_nv12(
        &self,
        planes: &[Nv12Planes<'_>],
        chart: SphericalMap,
    ) -> Result<Vec<u8>, StitchError> {
        crate::stitch::cpu::stitch_chart_rgba(
            planes,
            &self.stream_layout,
            &self.calib,
            &self.viewport_size,
            chart,
            self.color,
        )
    }

    /// Stitch one YUV420P frame set to RGBA through any [`SphericalMap`](crate::projection::SphericalMap).
    pub(crate) fn stitch_chart_yuv(
        &self,
        planes: &[Yuv420pPlanes<'_>],
        chart: SphericalMap,
    ) -> Result<Vec<u8>, StitchError> {
        crate::stitch::cpu::stitch_chart_rgba_yuv420p(
            planes,
            &self.stream_layout,
            &self.calib,
            &self.viewport_size,
            chart,
            self.color,
        )
    }
}

impl StitchExecutor for CpuExecutor {
    fn stitch(
        &mut self,
        planes: &[Nv12Planes<'_>],
        pose: RenderPose,
    ) -> Result<Vec<u8>, StitchError> {
        // Plane-size + camera-count validation lives in stitch_rgba, which
        // returns a typed error instead of panicking on a short/truncated frame.
        self.stitch_nv12(planes, pose)
    }

    fn output_dims(&self) -> (u32, u32) {
        (self.viewport_size.width, self.viewport_size.height)
    }

    fn name(&self) -> &'static str {
        "cpu"
    }
}
