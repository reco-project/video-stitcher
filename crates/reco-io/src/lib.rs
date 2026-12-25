//! Pluggable frame I/O for Reco.
//!
//! This crate provides [`reco_core::source::FrameSource`] and
//! [`reco_core::sink::OutputSink`] implementations backed by
//! FFmpeg (files, network streams) and GStreamer (live cameras).
//!
//! Enable backends via feature flags:
//! - `ffmpeg` (default): file decode/encode, RTSP video input, FFmpeg local muxing & RTMP/RTMPS egress adapters, and stacked-video replay wrappers (protocol availability depends on the FFmpeg build).
//! - `gpu` (default): native texture sources, GPU stitching, and GPU atlas replay recording. FFmpeg hardware codecs remain available without this feature.
//! - `gstreamer`: live camera capture (Jetson ISP, V4L2, etc.)
//! - `rpi`: Raspberry Pi FFmpeg hardware codec hooks
//! - `profiling`: tracing spans (forwards `reco-core/profiling`)

pub mod egress;

#[cfg(feature = "ffmpeg")]
pub mod ffmpeg;

#[cfg(feature = "ffmpeg")]
mod decode_stream;

mod decoder_cleanup;
pub use decoder_cleanup::DecoderCleanup;

#[cfg(feature = "gstreamer")]
pub mod gstreamer;

pub mod audio;
pub mod benchmark;
pub mod calibration_archive;
pub mod capabilities;
pub mod frame_sync;
/// Default shipping [`reco_core::detect::pipeline_event::PipelineEventSink`]:
/// writes each event as one JSON line. Wrap in `BackpressuredSink`
/// to keep serialization off the render thread.
pub mod jsonl_sink;
mod live_sync;
/// Application policy for retained lookahead images.
pub mod lookahead;
pub mod output;
pub mod project;
pub mod source;
pub mod system;
pub mod window;

#[cfg(feature = "ffmpeg")]
mod file_source;

#[cfg(feature = "ffmpeg")]
mod packet_ring;

#[cfg(feature = "ffmpeg")]
pub mod rtsp;

#[cfg(feature = "ffmpeg")]
pub mod stitch_job;

#[cfg(all(feature = "ffmpeg", feature = "gpu"))]
mod zero_copy;

pub mod stacked_video;

#[cfg(feature = "ffmpeg")]
pub use file_source::{FileSource, RecordingInspection, StackedGrid, inspect_recordings};

pub use source::{
    FileInput, GstreamerConfig, GstreamerPixelFormat, OpenMode, OpenedSource, RtspConfig,
    RtspInput, SourceKind, SourceOpenOptions, SourceSpec, SourceSpecError,
};

pub use benchmark::{
    BENCHMARK_REPORT_SCHEMA_VERSION, BenchmarkAi, BenchmarkInput, BenchmarkOutput,
    BenchmarkPerformance, BenchmarkSystem, ExportBenchmarkReport,
};

#[cfg(feature = "ffmpeg")]
pub use stitch_job::{
    CalibrationInput, OutputGeometry, ReplayConfig, StitchConfig, StitchError, StitchHooks,
    StitchInput, StitchResult, run_stitch_job,
};

pub use window::{ProcessingWindow, ProcessingWindowError, ResolvedWindow};

/// Initialize enabled backends. Call once at program start.
///
/// Currently initializes FFmpeg when the `ffmpeg` feature is active.
/// GStreamer initializes lazily on first pipeline creation.
pub fn init() {
    #[cfg(feature = "ffmpeg")]
    ffmpeg::init();
}
