//! Transport-agnostic asynchronous live egress engine and optional FFmpeg output adapters.
//!
//! The core egress engine ([`LiveEgress`], [`EgressSender`], [`PacketSink`], [`EgressControl`],
//! [`StreamMonitor`]) compiles with zero FFmpeg dependencies (`--no-default-features`) and
//! provides:
//!
//! - Decoupled producer ([`EgressSender`]) and worker controller ([`LiveEgress`]) handles
//!   so producers can attach, swap, or detach live sessions without blocking on thread joins.
//! - Freshness-aware bounded GOP queuing capped by packet count, payload bytes, and
//!   wall-clock / media-span age, dropping evicted packets outside the queue mutex.
//! - Cooperative cancellation, wakeable waits, separate per-operation vs finish deadlines,
//!   periodic idle transport polling ([`PacketSink::poll_idle`]), and bounded shutdown.
//! - Explicit fatal vs transient error classification, capped jittered exponential backoff
//!   reset only after sustained healthy publishing, honest `Connecting -> Live` transitions,
//!   and discontinuity signaling.
//! - Lock-free [`StreamMonitor`] telemetry with session-generation isolation.
//!
//! When the `ffmpeg` feature is enabled, crate-internal FFmpeg adapters power local
//! container muxing and non-blocking live RTMP/RTMPS/SRT teeing inside `VideoEncoder`.

mod control;
mod engine;
mod queue;

#[cfg(feature = "ffmpeg")]
mod ffmpeg_adapter;
#[cfg(feature = "ffmpeg")]
mod rtmp;

#[cfg(test)]
mod core_tests;
#[cfg(all(test, feature = "ffmpeg"))]
mod tests;

pub use control::{EgressControl, EgressError, StreamMonitor, StreamStatus, WaitResult};
pub use engine::{EgressOptions, EgressSender, LiveEgress, PacketSink};
pub use queue::{PacketKind, PacketMeta, WriteContext};

#[cfg(feature = "ffmpeg")]
pub(crate) use engine::DEFAULT_NETWORK_TIMEOUT;

#[cfg(feature = "ffmpeg")]
pub(crate) use ffmpeg_adapter::{
    LocalMuxer, OwnedParameters, PacketDestination, PacketTee, can_substitute_silence,
    validate_metadata_comment,
};

#[cfg(all(test, feature = "ffmpeg"))]
pub(crate) use ffmpeg_adapter::{FfmpegPacket, OwnedPacket, set_container_metadata_tag};

#[cfg(feature = "ffmpeg")]
pub(crate) use rtmp::{LeadingSilence, NetworkSink, SilentAudioFrame, validate_rtmp_tee};
