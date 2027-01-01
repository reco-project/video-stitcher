//! Calibration-aware image support for completed detections, independent of frame residency.

use reco_core::calibration::{Calibration, CalibrationError};
use reco_core::detect::{DetectionFilter, detector::Detection};
use reco_core::projection::{SourcePoint, field::FieldBoundary};
use std::collections::HashMap;

/// Which points of a source-image detection must lie inside the selected field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RoiAnchor {
    /// Bounding-box centre, suitable for point-like targets such as balls.
    #[default]
    Center,
    /// Bottom centre and the point three quarters down the box, suitable for upright players.
    Bottom,
    /// Top centre and the point one quarter down the box, for upside-down inputs.
    Top,
}

impl RoiAnchor {
    fn passes(self, detection: &Detection, boundary: &FieldBoundary) -> bool {
        let center = f64::from(detection.center_y);
        let height = f64::from(detection.height);
        let ys = match self {
            Self::Center => [center; 2],
            Self::Bottom => [center + height * 0.5, center + height * 0.25],
            Self::Top => [center - height * 0.5, center - height * 0.25],
        };
        let point = |y| SourcePoint {
            camera: detection.camera,
            position: [f64::from(detection.center_x), y],
        };
        boundary.owns(point(ys[0])) && ys.into_iter().all(|y| boundary.contains(point(y)))
    }
}

/// Field filtering against the accepted calibration, with explicit per-class box anchors.
///
/// The derived mapping is reused while [`Calibration::same_parameters`] holds (ignoring save provenance `metadata`/`archive`) and cleared on [`DetectionFilter::reset`]. No ROI means no filtering. Invalid field geometry returns an error, never an implicit unfiltered fallback. Retention preserves ordering, metadata and the detection vector's allocation.
#[derive(Default)]
pub struct RoiFilter {
    cached: Option<(Calibration, Option<FieldBoundary>)>,
    class_anchors: HashMap<u16, RoiAnchor>,
}

impl RoiFilter {
    /// Override the default bounding-box anchor for one class.
    pub fn with_class_anchor(mut self, class: u16, anchor: RoiAnchor) -> Self {
        self.class_anchors.insert(class, anchor);
        self
    }

    /// Filter a completed batch using the current document, rebuilding only when calibration parameters change.
    pub fn retain(
        &mut self,
        calibration: &Calibration,
        detections: &mut Vec<Detection>,
    ) -> Result<(), CalibrationError> {
        if !self
            .cached
            .as_ref()
            .is_some_and(|(previous, _)| previous.same_parameters(calibration))
        {
            let boundary = calibration.field_boundary()?;
            self.cached = Some((calibration.clone(), boundary));
        }
        if let Some((_, Some(boundary))) = &self.cached {
            detections.retain(|d| {
                self.class_anchors
                    .get(&d.class_id)
                    .copied()
                    .unwrap_or(RoiAnchor::Center)
                    .passes(d, boundary)
            });
        }
        Ok(())
    }
}

impl DetectionFilter for RoiFilter {
    fn retain(
        &mut self,
        calibration: &Calibration,
        detections: &mut Vec<Detection>,
    ) -> Result<(), CalibrationError> {
        self.retain(calibration, detections)
    }

    fn reset(&mut self) {
        let Self {
            cached,
            class_anchors: _,
        } = self;
        *cached = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::{CalibrationMetadata, FieldCorners, Framing, Lens};
    use reco_core::projection::Cylinder;

    #[test]
    fn reset_evicts_cached_boundary_and_preserves_anchors_while_provenance_reuses_cache() {
        let mut cal = Calibration::new(
            vec![Lens::flat(1920, 1080)],
            Cylinder::default(),
            Framing::default(),
        );
        cal.field_corners = Some(FieldCorners::new(
            [[0.4, 0.2], [0.6, 0.2], [0.6, 0.8], [0.4, 0.8]].map(|position| {
                reco_core::projection::RigPoint::Source(SourcePoint {
                    camera: 0,
                    position,
                })
            }),
        ));
        cal.validate().unwrap();

        let make_box = |class_id| Detection {
            camera: 0,
            class_id,
            confidence: 0.9,
            center_x: 0.5,
            center_y: 0.7,
            width: 0.1,
            height: 0.4,
        };

        let mut policy = RoiFilter::default().with_class_anchor(1, RoiAnchor::Bottom);
        let mut boxes = vec![make_box(0), make_box(1)];
        policy.retain(&cal, &mut boxes).unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].class_id, 0);
        assert!(policy.cached.is_some());

        // Provenance-only change must reuse the cached entry rather than rebuilding.
        let mut with_meta = cal.clone();
        with_meta.metadata = Some(CalibrationMetadata {
            saved_at: "2026-05-01T00:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: Some("p".into()),
            source_footage: vec![],
        });
        let mut more = vec![make_box(0), make_box(1)];
        policy.retain(&with_meta, &mut more).unwrap();
        assert_eq!(more.len(), 1);
        assert!(policy.cached.as_ref().unwrap().0.metadata.is_none());

        // Reset evicts cached geometry while preserving configured class anchors.
        DetectionFilter::reset(&mut policy);
        assert!(policy.cached.is_none());
        let mut after_reset = vec![make_box(0), make_box(1)];
        policy.retain(&cal, &mut after_reset).unwrap();
        assert!(policy.cached.is_some());
        assert_eq!(after_reset.len(), 1);
        assert_eq!(after_reset[0].class_id, 0);
    }
}
