//! Tracker implementations for reco-autocam.
//!
//! Each tracker implements the
//! [`Tracker`](reco_core::detect::tracker::Tracker) contract, turning a
//! per-frame stream of [`MappedDetection`](reco_core::detect::mapped_detection::MappedDetection)s
//! into a [`TrackedEntity`](reco_core::detect::tracker::TrackedEntity)
//! list a panner can consume.
//!
//! Layout:
//! - `coaster` — fixed-budget coast countdown used by the ball tracker.
//! - `ball` — [`BallTracker`], the singleton ball tracker:
//!   player-anchor → nearest-to-last with cross-cam handoff → coast.
//! - `class_provider` — [`ClassProvider`], a stateless per-class
//!   projector (no identity, no coast: a point-cloud panner only needs
//!   this frame's points).

mod ball;
mod class_provider;
mod coaster;

#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
pub(crate) use ball::BallTracker;
#[cfg(any(feature = "ort", feature = "tensorrt-native", feature = "ncnn", test))]
pub(crate) use class_provider::ClassProvider;
