//! Detection, tracking, and camera-control vocabulary.
//!
//! Trait definitions for the detector -> tracker -> panner chain.
//! Implementations live in `reco-detect` and `reco-autocam`.

pub mod detector;
pub mod inference;
pub mod mapped_detection;
pub mod panner;
pub mod pipeline_event;
pub mod tracker;

/// Post-inference image-support policy, independent of detector backend and frame residency.
///
/// Filtering decisions must depend only on calibration parameters
/// ([`Calibration::same_parameters`](crate::calibration::Calibration::same_parameters)),
/// not save provenance (`metadata`/`archive`), because provenance-only calibration
/// updates preserve cached detections and do not call [`Self::reset`].
pub trait DetectionFilter: Send {
    /// Retain accepted observations before source-to-world mapping, using the current validated document.
    fn retain(
        &mut self,
        calibration: &crate::calibration::Calibration,
        detections: &mut Vec<detector::Detection>,
    ) -> Result<(), crate::calibration::CalibrationError>;

    /// Clear any cached calibration-derived state while preserving filter configuration.
    ///
    /// Called by [`Session`](crate::session::Session) when a live calibration
    /// update changes calibration parameters.
    fn reset(&mut self);
}
