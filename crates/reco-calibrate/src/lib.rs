//! Native stereo calibration from overlapping images.
//!
//! Direct luma alignment with unified trust-region reflective (`basin::Trf`) optimization.
//! Supplied optics anchor fitting (with bounded per-camera `fx`/`k1`/`cy` trim
//! when both profiles are supplied); missing optics are estimated for stitching,
//! not certified as reusable lens profiles.
//! One synchronized pair fits the model; later pairs independently verify the
//! overlap before automatic application. Consumers must explicitly accept a
//! needs-review candidate before applying or saving it.

#![deny(unsafe_code)]

#[cfg(any(feature = "io", test))]
mod audio_sync;
mod direct;
mod error;
pub mod lens_database;
#[cfg(any(feature = "io", test))]
mod pipeline;
#[cfg(any(feature = "io", test))]
mod sampling;
#[cfg(any(feature = "io", test))]
mod telemetry;
mod types;
#[cfg(feature = "io")]
pub mod video;

pub use error::CalibrateError;
pub use types::{
    CalibrationAssessment, CalibrationConfig, CalibrationProgress, CalibrationResult,
    CalibrationStep, LensProfileInfo, LensProfileSummary, LumaFrame, OverlapBand, OverlapCheck,
    ProfileSource, ReviewDiagnostics, ReviewGate,
};

/// Fit synchronized luma images using supplied optics where available and estimate missing optics.
///
/// Images must represent each lens's complete reference image. Resizing is supported; cropping requires updated intrinsics.
/// All pairs for each camera must share valid tightly packed luma dimensions. Work is bounded to 16 pairs and a 60-second native deadline.
/// Cancellation is checked throughout native work. The returned assessment controls automatic application, not lens certification.
pub fn calibrate(
    frames: &[(LumaFrame, LumaFrame)],
    profiles: [Option<&reco_core::calibration::Lens>; 2],
    interrupted: &std::sync::atomic::AtomicBool,
) -> Result<CalibrationResult, CalibrateError> {
    direct::calibrate(frames, profiles, interrupted)
}
