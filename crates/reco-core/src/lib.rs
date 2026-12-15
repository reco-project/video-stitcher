//! # reco-core
//!
//! Calibrated panoramic rendering with shared CPU and GPU session orchestration.
//!
//! [`calibration::Calibration`] owns lenses, projection geometry and rig framing.
//! [`Session`] owns the stitch executor, coverage/pose resolution, optional AI
//! detection/tracking/panning, preview presentation, lookahead scheduling, and
//! output sink fan-out. [`pose_control::PoseControl`] handles direct render-space
//! viewport pan/zoom input.
//!
//! CPU rendering, calibrated geometry and session orchestration build without the
//! default `gpu` feature; GPU execution, native image imports and preview/readback
//! require `gpu`.

#[cfg(feature = "profiling")]
#[doc(hidden)]
pub use tracing::info_span as __profile_span;

/// Create a scope-bound tracing span when `reco-core`'s `profiling` feature is enabled.
/// Otherwise expands to nothing without evaluating its arguments.
#[cfg(feature = "profiling")]
#[macro_export]
macro_rules! profile_scope {
    ($name:expr $(, $($fields:tt)+)?) => {
        let _span = $crate::__profile_span!($name $(, $($fields)+)?).entered();
    };
}

#[cfg(not(feature = "profiling"))]
#[macro_export]
macro_rules! profile_scope {
    ($name:expr $(, $($fields:tt)+)?) => {};
}

/// Re-export of [`wgpu`] for windowed consumers that need surface management.
#[cfg(feature = "gpu")]
pub use wgpu;

pub mod calibration;
pub mod detect;
pub mod geometry;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod lens;
pub mod log_throttle;
mod lookahead;
pub mod pose_control;
pub mod projection;
pub mod render;
pub mod session;
pub mod sink;
pub mod source;
pub mod stitch;
pub mod telemetry;

pub use session::Session;
