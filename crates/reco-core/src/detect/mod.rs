//! Detection, tracking, and camera-control vocabulary.
//!
//! Trait definitions for the detector -> tracker -> panner
//! chain. Implementations live in reco-detect (detector backends) and reco-autocam
//! (trackers, panners).

pub mod detector;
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
    /// Called by [`StitchCore`](crate::core::StitchCore) when a live calibration
    /// update changes calibration parameters.
    fn reset(&mut self);
}

/// Shared interface for types that accept detection/tracking/panning
/// configuration. Implemented by both [`StitchCore`](crate::core::StitchCore)
/// and `StitchSession` (with the `gpu` feature), so consumers like
/// `reco_autocam::setup_autocam` can configure either without duplication.
pub trait DetectionTarget {
    /// Replace the post-inference policy, or remove it with `None`.
    fn set_detection_filter(&mut self, filter: Option<Box<dyn DetectionFilter>>);
    /// Attach a detector backend.
    fn set_detector(&mut self, detector: Box<dyn detector::Detector>);
    /// Set the detection interval (run every N frames).
    fn set_detection_interval(&mut self, interval: u64);
    /// Attach a ball tracker.
    fn set_ball_tracker(&mut self, tracker: Box<dyn tracker::Tracker>);
    /// Attach a player tracker.
    fn set_player_tracker(&mut self, tracker: Box<dyn tracker::Tracker>);
    /// Attach a panner that resolves viewport pose from tracked state.
    fn set_panner(&mut self, panner: Box<dyn panner::Panner>);
    /// Source frame dimensions `(width, height)` per camera.
    fn source_sizes(&self) -> &[(u32, u32)];
    /// The GPU context, when the target renders on a GPU executor.
    /// `None` on CPU engines; GPU-dependent detector setups (zero-copy
    /// imports, wgpu preprocessing) skip themselves so the caller falls
    /// back to CPU inference.
    #[cfg(feature = "gpu")]
    fn gpu(&self) -> Option<&crate::gpu::GpuContext>;
}
