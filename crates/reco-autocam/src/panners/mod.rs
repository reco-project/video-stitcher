//! Panner implementations for reco-autocam.
//!
//! Panners consume a [`WorldState`](reco_core::detect::tracker::WorldState)
//! each frame and emit a
//! [`WorldPose`](reco_core::geometry::WorldPose).
//!
//! - Field panner (configured via [`FieldPannerConfig`]): trimmed-robust player
//!   cluster with ball blend and dynamic FOV.
//! - [`FilePanner`]: replays precomputed trajectory from CSV.
//! - [`SweepPanner`]: deterministic debug pan.
//!
//! The session supplies future world states within the configured lookahead.

mod field;
mod file_panner;
mod sweep;

#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn"))]
pub(crate) use field::FieldPanner;
pub use field::{ClusterMode, FieldPannerConfig, FramingMode, PRESET_NAMES};
pub use file_panner::FilePanner;
pub use sweep::SweepPanner;
