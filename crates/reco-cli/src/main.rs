//! Reco CLI — panoramic video stitching from the command line.
//!
//! ```text
//! reco stitch left.mp4 right.mp4 --calibration match.json -o output.mp4
//! ```

mod calibrate;
#[cfg(feature = "gstreamer")]
mod camera;
#[cfg(test)]
mod docs_export_tests;
mod helpers;
mod info;
mod path_guard;
mod preview;
#[cfg(feature = "profiling")]
mod profiling;
mod project;
#[cfg(feature = "gstreamer")]
mod snapshot;
mod stitch;

use clap::{Parser, Subcommand};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Hint NVIDIA Optimus hybrid-graphics drivers on Windows to select the
/// high-performance GPU so DX12 and D3D11VA bind to the discrete adapter.
#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static NvOptimusEnablement: u32 = 1;

/// Hint AMD PowerXpress / Switchable Graphics drivers on Windows to select the
/// high-performance GPU so DX12 and D3D11VA bind to the discrete adapter.
#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

/// Effective CLI log verbosity derived from `-v`/`-q` and command mode when `RUST_LOG` is unset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LogVerbosity {
    Quiet,
    Default,
    Debug,
    Trace,
}

impl LogVerbosity {
    fn from_cli(verbose: u8, quiet: bool, json_stdout: bool) -> Self {
        if verbose >= 2 {
            Self::Trace
        } else if verbose == 1 {
            Self::Debug
        } else if quiet || json_stdout {
            Self::Quiet
        } else {
            Self::Default
        }
    }
}

/// Default `EnvFilter` directive string when `RUST_LOG` is unset.
///
/// Keeps noisy third-party GPU/inference crates (`ort::logging`, `wgpu_core`,
/// `wgpu_hal`, `naga`) at `warn` even when `-v`/`-vv` raises Reco crates to
/// `debug`/`trace`.
pub(crate) fn default_log_filter(verbosity: LogVerbosity) -> &'static str {
    match verbosity {
        LogVerbosity::Quiet => "warn",
        LogVerbosity::Default => "info,ort::logging=warn,wgpu_core=warn,wgpu_hal=warn,naga=warn",
        LogVerbosity::Debug => {
            "info,reco=debug,reco_core=debug,reco_io=debug,reco_interop=debug,\
             reco_detect=debug,reco_autocam=debug,reco_calibrate=debug,\
             ort::logging=warn,wgpu_core=warn,wgpu_hal=warn,naga=warn"
        }
        LogVerbosity::Trace => {
            "info,reco=trace,reco_core=trace,reco_io=trace,reco_interop=trace,\
             reco_detect=trace,reco_autocam=trace,reco_calibrate=trace,\
             ort::logging=warn,wgpu_core=warn,wgpu_hal=warn,naga=warn"
        }
    }
}

/// Build the CLI `EnvFilter`, preferring an explicit `RUST_LOG` over CLI flags.
pub(crate) fn build_env_filter(verbosity: LogVerbosity) -> tracing_subscriber::EnvFilter {
    tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_log_filter(verbosity)))
}

/// Install the standard tracing subscriber without Chrome trace recording.
///
/// Always writes diagnostic logs to `stderr` so `stdout` stays clean for
/// progress output and `reco info`. `try_init()` registers `LogTracer` with
/// the subscriber's `max_level_hint()` so disabled `log::*` calls stay on the
/// atomic fast path.
fn init_tracing(verbosity: LogVerbosity) {
    use tracing_subscriber::{fmt, prelude::*};

    let filter = build_env_filter(verbosity);
    let fmt_layer = fmt::layer()
        .with_writer(std::io::stderr)
        .with_target(true)
        .with_level(true);
    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(fmt_layer)
        .try_init();
}

/// Concise one-line startup banner for processing commands.
fn format_startup_banner() -> String {
    let git_suffix = option_env!("GIT_HASH")
        .filter(|h| !h.is_empty())
        .map(|h| format!(" ({h})"))
        .unwrap_or_default();
    format!(
        "Reco CLI v{}{git_suffix} ({}/{})",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

#[cfg(target_os = "linux")]
fn quiet_libva_info_by_default() {
    if std::env::var_os("LIBVA_MESSAGING_LEVEL").is_none() {
        // SAFETY: This runs at CLI process startup, before we install the
        // Ctrl-C handler or start decode/encode worker threads. Callers can
        // still opt back into libva info logs by setting the env var.
        unsafe {
            std::env::set_var("LIBVA_MESSAGING_LEVEL", "1");
        }
    }
}

/// Install a panic hook that captures the panic context (thread, location,
/// payload, backtrace) as a structured `tracing::error!` event before the
/// default hook runs.
fn install_panic_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current()
            .name()
            .unwrap_or("<unnamed>")
            .to_owned();
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown>".into());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".into()
        };
        let backtrace = std::backtrace::Backtrace::force_capture();
        tracing::error!(
            target: "panic",
            thread = %thread,
            location = %location,
            payload = %payload,
            backtrace = %backtrace,
            "panic caught by tracing panic hook"
        );
        default_hook(info);
    }));
}

#[derive(Parser)]
#[command(
    name = "reco",
    version,
    about = "GPU-accelerated panoramic video stitching",
    long_about = "Reco stitches two camera feeds into a seamless panoramic sports view.\n\
                  Designed for sports filming with open-source hardware flexibility."
)]
struct Cli {
    /// Increase log verbosity (`-v` for debug, `-vv` for trace). Overridden by `RUST_LOG`.
    #[arg(
        short = 'v',
        long = "verbose",
        action = clap::ArgAction::Count,
        global = true,
        conflicts_with = "quiet"
    )]
    verbose: u8,

    /// Reduce log output to warnings and errors only. Overridden by `RUST_LOG`.
    #[arg(short = 'q', long = "quiet", global = true, conflicts_with = "verbose")]
    quiet: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum OutputSize {
    /// Derive output dimensions and fixed pose from the calibration geometry.
    Native,
}

#[derive(Subcommand)]
// CLI subcommand variants are inherently size-imbalanced (Stitch carries
// many optional args); boxing individual fields would only obscure the
// flag mapping. The enum is constructed once at startup, so the size gap
// is irrelevant.
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Stitch camera video files or RTSP feeds into a panoramic output.
    Stitch {
        /// Input videos, one per physical stream in projection order (e.g. two
        /// for dual-camera rigs, one with `--input-layout` for frame-packed rigs
        /// or `--replay` recordings, or one for mono Panini / Equirectangular /
        /// Cylinder panoramas). Chain multi-segment recordings per input with `;`
        /// (e.g. `a1.mp4;a2.mp4 b1.mp4;b2.mp4`). RTSP inputs require `--rtsp-fps`
        /// and `--rtsp-offsets-us`.
        #[arg(required = true, num_args = 1..)]
        inputs: Vec<String>,

        /// Frame-packed tile layout for a single stacked input file: `vstack`
        /// (vertical stack, matches `--replay` and `ffmpeg vstack`), `hstack`
        /// (horizontal stack / side-by-side), or `ROWSxCOLS` (e.g. `2x1`, `1x2`,
        /// `2x2`, row-major camera order).
        #[arg(long, value_name = "LAYOUT", value_parser = stitch::input::parse_input_layout, conflicts_with = "sync_offset_ms")]
        input_layout: Option<stitch::input::InputLayout>,

        #[command(flatten)]
        live_input: stitch::input::LiveInputArgs,

        /// Copy audio from this zero-based input index, route an external source ('external:<PATH_OR_URL>'), or 'none' to disable source audio. Stream-copied by default; transcoded to AAC when audio cleanup or commentary is enabled.
        #[arg(long, default_value = "0", value_parser = stitch::input::parse_audio_source)]
        audio_source: reco_io::output::AudioMode,

        /// Enable standard outdoor sports audio cleanup (100 Hz wind high-pass filter and loudness leveler).
        #[arg(long, default_value_t = false)]
        audio_cleanup: bool,

        /// Enable 2nd-order Butterworth wind high-pass filter at cutoff HZ (20..=500; overrides --audio-cleanup default).
        #[arg(long, value_name = "HZ", value_parser = stitch::input::parse_audio_highpass)]
        audio_highpass: Option<f32>,

        /// Enable real-time loudness leveling with noise gate and soft-knee peak limiter.
        #[arg(long, default_value_t = false)]
        audio_level: bool,

        /// External commentary audio file, pipe/FIFO, or stream URL mixed over primary audio with auto-ducking.
        #[arg(long, value_name = "PATH_OR_URL")]
        commentary: Option<std::path::PathBuf>,

        /// Commentary track gain in dB (-24.0..=24.0, default 0.0).
        #[arg(
            long,
            value_name = "DB",
            default_value_t = 0.0,
            allow_hyphen_values = true,
            value_parser = stitch::input::parse_commentary_gain_db
        )]
        commentary_gain_db: f32,

        /// Automatic primary-bed ducking attenuation in dB when commentary voice is active (-24.0..=0.0, default -10.0; 0 disables ducking).
        #[arg(
            long,
            value_name = "DB",
            default_value_t = reco_io::output::DEFAULT_COMMENTARY_DUCKING_DB,
            allow_hyphen_values = true,
            value_parser = stitch::input::parse_commentary_ducking_db
        )]
        commentary_ducking_db: f32,

        /// Commentary timestamp delay offset in milliseconds (`auto` aligns to pipeline delay, or signed milliseconds).
        #[arg(
            long,
            value_name = "MS",
            default_value = "auto",
            allow_hyphen_values = true,
            value_parser = stitch::input::parse_audio_delay_ms
        )]
        commentary_delay_ms: reco_io::output::AudioDelaySync,

        /// Mute local recording audio independently of live egress.
        #[arg(long, default_value_t = false)]
        mute_local: bool,

        /// Mute live egress audio independently of local recording.
        #[arg(long, default_value_t = false)]
        mute_live: bool,

        /// Manual audio delay offset in milliseconds (positive delays audio, negative advances; default `auto` aligns to pipeline delay).
        #[arg(
            long,
            value_name = "MS",
            default_value = "auto",
            allow_hyphen_values = true,
            value_parser = stitch::input::parse_audio_delay_ms
        )]
        audio_delay_ms: reco_io::output::AudioDelaySync,

        /// Path to the calibration JSON file.
        #[arg(short, long)]
        calibration: String,

        /// Output file path.
        #[arg(short, long, default_value = "output.mp4")]
        output: String,

        /// Also publish H.264 + AAC/MP3 to RTMP/RTMPS, paced at media speed. Keeps the recording if streaming fails.
        #[arg(long)]
        stream_url: Option<String>,

        /// Output sizing mode. Use `native` to derive output dimensions and
        /// fixed pose from the calibration at 1:1 center scale with zero borders.
        #[arg(
            long,
            value_enum,
            conflicts_with_all = [
                "width",
                "height",
                "panorama_arc",
                "panorama_vertical_fov",
                "model",
                "trajectory",
            ]
        )]
        size: Option<OutputSize>,

        /// Maximum output width in pixels when using `--size native`.
        /// Scales down proportionally while preserving the native aspect ratio.
        #[arg(long, requires = "size", value_parser = parse_max_width)]
        max_width: Option<u32>,

        /// Output width in pixels (default: 1920). Conflicts with `--size native`.
        #[arg(long)]
        width: Option<u32>,

        /// Output height in pixels (default: 1080). Conflicts with `--size native`.
        #[arg(long)]
        height: Option<u32>,

        /// Start processing at this time offset (seconds).
        #[arg(long)]
        start_time: Option<f64>,

        /// Stop processing at this time offset (seconds).
        #[arg(long)]
        end_time: Option<f64>,

        /// Hard cap on the number of output frames (must be >= 1).
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
        max_frames: Option<u64>,

        /// Force a specific encoder (e.g., h264_nvenc, hevc_nvenc, libx264). Auto-detects by default.
        #[arg(long)]
        encoder: Option<String>,

        /// VAAPI render node or NVENC GPU index. Requires --encoder.
        #[arg(long, requires = "encoder")]
        encoder_device: Option<String>,

        /// Output codec (h264, hevc, av1). With automatic encoder selection, SDR
        /// defaults to 8-bit H.264 and HDR passthrough to 10-bit HEVC Main 10.
        /// Selecting H.264, FLV/RTMP, or `--cpu` on HDR sources automatically
        /// applies HDR-to-SDR tone-mapping unless `--tone-map off` is passed.
        #[arg(long)]
        codec: Option<String>,

        /// Output bit depth: auto (default), 8, or 10. `auto` selects 10-bit HEVC
        /// Main 10 for GPU HDR passthrough and 8-bit otherwise; `10` forces 10-bit
        /// HEVC Main 10 (including 10-bit SDR BT.709) on GPU.
        #[arg(long, default_value = "auto")]
        bit_depth: reco_io::output::BitDepthPolicy,

        /// HDR-to-SDR tone-mapping: auto (default), off, bt2390, or reinhard.
        /// `auto` preserves HDR for 10-bit HEVC and applies ITU-R BT.2390 when
        /// outputting 8-bit, H.264, FLV/RTMP, or `--cpu`.
        #[arg(long, default_value = "auto")]
        tone_map: reco_io::output::ToneMapPolicy,

        /// Single-pass color grading preset: none (default), daylight, dramatic, vivid, or auto.
        #[arg(long, default_value = "none")]
        color_preset: reco_core::render::color::ColorGradePreset,

        /// Dynamic inter-camera exposure and color matching: off (default) or auto.
        #[arg(long, default_value = "off")]
        color_match: reco_core::render::color::ColorMatchMode,

        /// Quality preset: fast, balanced, high.
        #[arg(long, default_value = "balanced")]
        quality: String,

        /// Angular Voronoi seam blend width in radians (0.0–0.5). 0 = hard edge.
        /// Overrides the calibration's saved value; when omitted, the calibration decides.
        #[arg(long, value_parser = parse_blend)]
        blend: Option<f32>,

        /// Manual angular nudge of the Voronoi seam in radians (within ±π/4).
        /// `0.0` = calibration's geometric bisector. Overrides the calibration's
        /// saved value; when omitted, the calibration decides.
        #[arg(long, allow_hyphen_values = true, value_parser = parse_seam_offset)]
        seam_offset: Option<f32>,

        /// Draw a thin debug line at the exact seam position (offset included).
        /// Pure visualization aid for tuning calibration; has no effect on the
        /// blend math itself.
        #[arg(long, default_value_t = false)]
        show_seam_line: bool,

        /// Output projection map (`perspective`, `panini`, `equirectangular`, or `cylinder`).
        /// Defaults to `perspective`, or `panini` when `--panorama-arc` is specified.
        #[arg(long, value_enum)]
        output_projection: Option<stitch::OutputProjection>,

        /// Generalized Panini compression factor `d` in `[0.0, 2.0]` (default: 1.0 when Panini is active).
        #[arg(long, value_parser = parse_panini_d)]
        panini_d: Option<f64>,

        /// Fixed panorama horizontal extent in degrees; requires `--panorama-vertical-fov`
        /// (defaults `--output-projection` to `panini` when omitted).
        #[arg(long, requires = "panorama_vertical_fov")]
        panorama_arc: Option<f64>,

        /// Fixed panorama vertical extent in degrees; requires `--panorama-arc`.
        #[arg(long, requires = "panorama_arc")]
        panorama_vertical_fov: Option<f64>,

        /// Temporal offset in milliseconds for syncing cameras.
        /// Positive: skip right leading media (right started first).
        /// Negative: skip left leading media (left started first).
        #[arg(
            id = "sync_offset_ms",
            long = "sync-offset-ms",
            value_name = "MS",
            allow_hyphen_values = true,
            value_parser = parse_sync_offset_ms
        )]
        sync_offset_us: Option<i64>,

        /// Path to a YOLO ONNX model for ball detection and auto-panning.
        /// When provided, enables automatic camera direction that follows the ball.
        #[arg(long)]
        model: Option<String>,

        /// Run detection every N frames (default: 1 = every frame).
        /// Higher values reduce detection overhead. The panner uses
        /// the last known detections on skipped frames.
        #[arg(long, default_value_t = 1)]
        detection_interval: u64,

        /// Maximum future input in seconds for AI panning. Zero disables buffering.
        #[arg(long, default_value_t = 1.5)]
        lookahead: f64,

        /// Lookahead execution policy: auto (default), in-memory, packet-ring, or two-pass.
        /// `auto` uses in-memory buffering when it fits, falls back to the byte-bounded
        /// compressed packet ring, and uses two-pass execution on seekable offline inputs
        /// when memory is constrained.
        #[arg(long, default_value = "auto")]
        lookahead_mode: reco_core::session::LookaheadPolicy,

        /// Override retained lookahead image storage in bytes (not total process memory).
        #[arg(long)]
        lookahead_memory_bytes: Option<usize>,

        /// Tracking mode: "field" (ball + players, default), "ball"
        /// (ball only), "sweep" (no AI, debug pan). field is robust with
        /// COCO models; ball-only follows the weak COCO ball alone.
        #[arg(long, default_value = "field", value_parser = ["field", "ball", "sweep"])]
        tracking: String,

        /// Encoder quality on a 0-100 scale (higher = better). Overrides the
        /// quality preset with a precise value. Converted per encoder:
        /// CRF-style encoders map to `crf = 40 - (quality/100)*28`,
        /// VideoToolbox maps linearly to `global_quality` 30..=90, and
        /// MediaFoundation maps linearly to `quality` 35..=95. Examples:
        /// 80 = high quality, 65 = balanced, 50 = smaller files.
        #[arg(long = "quality-value")]
        quality_value: Option<u8>,

        /// Override encoder preset (e.g. ultrafast, veryfast, fast for x264; p1-p7 for NVENC).
        #[arg(long)]
        preset: Option<String>,

        /// Output container format. One of: `mp4` (default, finalized at
        /// close), `fmp4` (fragmented MP4, readable mid-write), `mkv`
        /// (Matroska, crash-safe + streamable), `mov` (QuickTime), or `flv`
        /// (Flash Video, SDR H.264/RTMP). Pick `mkv` or `fmp4` if you plan
        /// to tee the output to RTMP via a second ffmpeg with `-c copy`
        /// while the stitch is still running.
        #[arg(long)]
        container: Option<String>,

        /// Record pre-stitch source frames to this path as a vertically stacked
        /// (`vstack`) video file for later replay (`--input-layout vstack`) or
        /// cloud upload.
        #[arg(long)]
        replay: Option<String>,

        /// Downscale replay tiles to `WIDTHxHEIGHT` (e.g.
        /// `1280x720`, `854x480`). Reduces replay file size and
        /// CPU encode cost (libx264 at 1080p stacked crawls on
        /// ARM / Jetson). GPU pack path only: CPU-resident
        /// sources log a warn and record at source dims. Width
        /// must be divisible by 4; height must be even. Requires
        /// `--replay`.
        #[arg(long, value_parser = parse_wxh)]
        replay_scale: Option<(u32, u32)>,

        /// Request host-memory frame delivery instead of GPU zero-copy
        /// (hardware decoding is still used when available; pass `--cpu`
        /// to force software decoding). Needed when AI tracking uses CPU
        /// detection without TensorRT.
        #[arg(long, default_value_t = false)]
        no_zero_copy: bool,

        /// Stitch entirely on the CPU: software render + CPU decode,
        /// no GPU touched. Much slower; for GPU-less machines and for
        /// verifying output without GPU variance.
        #[arg(long, default_value_t = false)]
        cpu: bool,

        /// Record pipeline events (detections, filter decisions, pan
        /// decisions) to a JSONL file for offline analysis.
        #[arg(long)]
        events: Option<String>,

        /// Precomputed trajectory CSV (frame,yaw,pitch,fov). Overrides
        /// AI tracking with poses read from the file.
        #[arg(long)]
        trajectory: Option<String>,

        /// FieldPanner tuning as a JSON file (field mode). Only the keys
        /// present override the base, e.g. {"framing":"frame_all",
        /// "dead_zone_rad":0.087}. Overlays on --panner-preset if both set.
        #[arg(long = "panner-config")]
        panner_config: Option<String>,

        /// Named panner preset: broadcast (default), action, frame_all.
        #[arg(long = "panner-preset")]
        panner_preset: Option<String>,

        /// Write the privacy-safe full-session benchmark report JSON to this path.
        #[arg(long = "benchmark-json")]
        benchmark_json: Option<String>,
    },

    /// Open an interactive preview window to debug the stitch.
    Preview {
        /// Input videos in calibration order (one panorama, two cameras, or one
        /// frame-packed file with `--input-layout`). Chain segments within an
        /// input with `;`, as for `stitch`.
        #[arg(required = true, num_args = 1..)]
        inputs: Vec<String>,

        /// Frame-packed tile layout for a single stacked input file (`vstack`,
        /// `hstack`, or `ROWSxCOLS`, row-major camera order).
        #[arg(long, value_name = "LAYOUT", value_parser = stitch::input::parse_input_layout, conflicts_with = "sync_offset_ms")]
        input_layout: Option<stitch::input::InputLayout>,

        /// Path to the calibration JSON file.
        #[arg(short, long)]
        calibration: String,

        /// Window width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: u32,

        /// Window height in pixels.
        #[arg(long, default_value_t = 720)]
        height: u32,

        /// Temporal offset in milliseconds to sync left/right videos.
        /// Positive: skip right leading media (right started first).
        /// Negative: skip left leading media (left started first).
        #[arg(
            id = "sync_offset_ms",
            long = "sync-offset-ms",
            value_name = "MS",
            allow_hyphen_values = true,
            value_parser = parse_sync_offset_ms
        )]
        sync_offset_us: Option<i64>,

        /// Angular Voronoi seam blend width in radians (0.0–0.5). 0 = hard cut.
        /// Overrides the calibration's saved value; when omitted, the calibration decides.
        #[arg(long, value_parser = parse_blend)]
        blend: Option<f32>,

        /// Rig tilt in degrees. Rotates the entire scene to compensate for
        /// a tilted camera rig, straightening vertical lines at the edges.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        rig_tilt: f32,

        /// Single-pass color grading preset: none (default), daylight, dramatic, vivid, or auto.
        #[arg(long, default_value = "none")]
        color_preset: reco_core::render::color::ColorGradePreset,

        /// Dynamic inter-camera exposure and color matching: off (default) or auto.
        #[arg(long, default_value = "off")]
        color_match: reco_core::render::color::ColorMatchMode,
    },

    /// Stitch live camera feeds in real time.
    #[cfg(feature = "gstreamer")]
    Camera {
        /// Left camera device (sensor ID on Jetson, e.g. "0"; device path on Linux, e.g. "/dev/video0").
        #[arg(long)]
        left_device: String,

        /// Right camera device.
        #[arg(long)]
        right_device: String,

        /// Path to the calibration JSON file.
        #[arg(short, long)]
        calibration: String,

        /// Output file path.
        #[arg(short, long)]
        output: String,

        /// Capture width in pixels.
        #[arg(long, default_value_t = 3840)]
        capture_width: u32,

        /// Capture height in pixels.
        #[arg(long, default_value_t = 2160)]
        capture_height: u32,

        /// Capture frame rate.
        #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u32).range(1..))]
        capture_fps: u32,

        /// Output width in pixels.
        #[arg(long, default_value_t = 1920)]
        width: u32,

        /// Output height in pixels.
        #[arg(long, default_value_t = 1080)]
        height: u32,

        /// Force a specific encoder (e.g. "libx264", "h264_nvenc").
        #[arg(long)]
        encoder: Option<String>,

        /// VAAPI render node or NVENC GPU index. Requires --encoder.
        #[arg(long, requires = "encoder")]
        encoder_device: Option<String>,

        /// Output codec: h264, hevc, av1. Defaults to the named encoder's codec, or h264.
        #[arg(long)]
        codec: Option<String>,

        /// Quality preset: fast, balanced, high.
        #[arg(long, default_value = "fast")]
        quality: String,

        /// Angular Voronoi seam blend width in radians (0.0–0.5). 0 = hard cut.
        /// Overrides the calibration's saved value; when omitted, the calibration decides.
        #[arg(long, value_parser = parse_blend)]
        blend: Option<f32>,

        /// Maximum number of frames to capture (must be >= 1).
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
        max_frames: Option<u64>,

        /// Stop after this many seconds.
        #[arg(long)]
        end_time: Option<f64>,

        /// Path to a YOLO ONNX model for ball detection and auto-tracking.
        #[arg(long)]
        model: Option<String>,

        /// Detection interval: run detection every N frames (default: 1).
        #[arg(long, default_value_t = 1)]
        detection_interval: u64,

        /// Directory for periodic JPEG snapshots of the stitched output
        /// (live preview for the gameday web panel).
        #[arg(long)]
        snapshot_dir: Option<String>,

        /// Write a snapshot every N frames (default: 30). Only effective
        /// when --snapshot-dir is set.
        #[arg(long, default_value_t = 30)]
        snapshot_interval: u64,

        /// Maximum future input in seconds for live AI panning. Zero disables buffering.
        #[arg(long, default_value_t = 0.75)]
        lookahead: f64,

        /// Override retained lookahead image storage in bytes (not total process memory).
        #[arg(long)]
        lookahead_memory_bytes: Option<usize>,

        /// Encoder quality on a 0-100 scale (higher = better). Overrides the
        /// quality preset. See `stitch --help` for the full mapping table.
        #[arg(long = "quality-value")]
        quality_value: Option<u8>,

        /// Override encoder preset (e.g. ultrafast, veryfast, fast for x264; p1-p7 for NVENC).
        #[arg(long)]
        preset: Option<String>,

        /// Output container format. One of: `mp4` (default, needs
        /// close-time finalize), `fmp4` (fragmented MP4, streamable
        /// mid-write), `mkv` (Matroska, crash-safe + streamable).
        /// Use `mkv` for live recording (survives mid-session kills).
        #[arg(long)]
        container: Option<String>,

        /// RTMP stream URL for simultaneous file + stream output.
        /// The encoder writes the same packets to both the local
        /// file and this URL in a single encode pass (zero extra
        /// CPU). A silent audio track is added automatically for
        /// YouTube RTMP compatibility.
        #[arg(long)]
        stream_url: Option<String>,

        /// Tracking mode: `field` (ball + players, default), `ball`
        /// (ball only), `sweep` (no AI, slow pan; no --model needed).
        #[arg(long, default_value = "field", value_parser = ["field", "ball", "sweep"])]
        tracking: String,

        /// Disable the constrained-look coverage clamp. When off,
        /// the viewport can pan into black panorama edges — useful
        /// for sweeping the full coverage or debugging the coverage
        /// boundary itself.
        #[arg(long, default_value_t = false)]
        unconstrained: bool,

        /// Record pre-stitch source frames to this path as a
        /// stacked-video file. Same replay feature as
        /// `stitch --replay`.
        #[arg(long)]
        replay: Option<String>,

        /// Downscale replay tiles to `WIDTHxHEIGHT` (e.g.
        /// `1280x720`, `856x480`). GPU pack path only; width
        /// divisible by 4, height even. Requires `--replay`.
        #[arg(long, value_parser = parse_wxh)]
        replay_scale: Option<(u32, u32)>,

        /// Run live calibration instead of stitching. Captures frame
        /// pairs from the cameras and aligns their images. Confirmed
        /// results are written to the --calibration path.
        #[arg(long, default_value_t = false)]
        live_calibrate: bool,

        /// Number of frame pairs to sample for live calibration.
        #[arg(long, default_value_t = 4)]
        calibrate_frames: usize,

        /// Left camera lens profile JSON (for calibration).
        /// Missing optics are estimated from captured images.
        #[arg(long)]
        left_lens_profile: Option<String>,

        /// Fixed right camera lens profile JSON; omitted optics are estimated.
        #[arg(long)]
        right_lens_profile: Option<String>,

        /// External audio source path/URL (optionally prefixed with `external:`), or 'none' to disable audio.
        #[arg(long, default_value = "none", value_parser = stitch::input::parse_camera_audio_source)]
        audio_source: reco_io::output::AudioMode,

        /// Enable standard outdoor sports audio cleanup (100 Hz wind high-pass filter and loudness leveler).
        #[arg(long, default_value_t = false)]
        audio_cleanup: bool,

        /// Enable 2nd-order Butterworth wind high-pass filter at cutoff HZ (20..=500; overrides --audio-cleanup default).
        #[arg(long, value_name = "HZ", value_parser = stitch::input::parse_audio_highpass)]
        audio_highpass: Option<f32>,

        /// Enable real-time loudness leveling with noise gate and soft-knee peak limiter.
        #[arg(long, default_value_t = false)]
        audio_level: bool,

        /// Mute local recording audio independently of live egress.
        #[arg(long, default_value_t = false)]
        mute_local: bool,

        /// Mute live egress audio independently of local recording.
        #[arg(long, default_value_t = false)]
        mute_live: bool,

        /// Primary audio delay offset in milliseconds (`auto` aligns external live audio to pipeline delay, or signed milliseconds).
        #[arg(
            long,
            value_name = "MS",
            default_value = "auto",
            allow_hyphen_values = true,
            value_parser = stitch::input::parse_audio_delay_ms
        )]
        audio_delay_ms: reco_io::output::AudioDelaySync,

        /// External commentary audio file, pipe/FIFO, or stream URL mixed over primary audio with auto-ducking.
        #[arg(long, value_name = "PATH_OR_URL")]
        commentary: Option<std::path::PathBuf>,

        /// Commentary track gain in dB (-24.0..=24.0, default 0.0).
        #[arg(
            long,
            value_name = "DB",
            default_value_t = 0.0,
            allow_hyphen_values = true,
            value_parser = stitch::input::parse_commentary_gain_db
        )]
        commentary_gain_db: f32,

        /// Automatic primary-bed ducking attenuation in dB when commentary voice is active (-24.0..=0.0, default -10.0; 0 disables ducking).
        #[arg(
            long,
            value_name = "DB",
            default_value_t = reco_io::output::DEFAULT_COMMENTARY_DUCKING_DB,
            allow_hyphen_values = true,
            value_parser = stitch::input::parse_commentary_ducking_db
        )]
        commentary_ducking_db: f32,

        /// Commentary timestamp delay offset in milliseconds (`auto` aligns to pipeline delay, or signed milliseconds).
        #[arg(
            long,
            value_name = "MS",
            default_value = "auto",
            allow_hyphen_values = true,
            value_parser = stitch::input::parse_audio_delay_ms
        )]
        commentary_delay_ms: reco_io::output::AudioDelaySync,
    },

    /// Align overlapping camera images and verify the fit on unused frames.
    Calibrate(calibrate::Args),

    /// Manage and stitch multi-segment, multi-period project manifests.
    Project(project::Args),

    /// Display GPU, codec, zero-copy decode, and AI detector capabilities.
    Info {
        /// Emit machine-readable JSON instead of human-readable text.
        #[arg(long)]
        json: bool,
    },
}

/// Parse and validate blend width to [0.0, 0.5] radians.
fn parse_blend(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if v.is_finite() && (0.0..=0.5).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{v} is not in 0.0..=0.5"))
    }
}

/// Parse a signed synchronization offset in milliseconds into integer microseconds.
pub(crate) fn parse_sync_offset_ms(s: &str) -> Result<i64, String> {
    reco_core::calibration::FrameSync::parse_offset_ms(s).map_err(|e| e.to_string())
}

/// Parse and validate seam offset to [-SEAM_OFFSET_RANGE, SEAM_OFFSET_RANGE].
fn parse_seam_offset(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("{e}"))?;
    let limit = reco_core::projection::SEAM_OFFSET_RANGE;
    if v.is_finite() && (-limit..=limit).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{v} is not in -{limit}..={limit}"))
    }
}

/// Parse and validate `--max-width` (>= 2 pixels).
fn parse_max_width(s: &str) -> Result<u32, String> {
    let v: u32 = s.parse().map_err(|e| format!("{e}"))?;
    if v < 2 {
        return Err(format!("--max-width must be at least 2, got {v}"));
    }
    Ok(v)
}

/// Parse and validate `--panini-d` in `[0.0, MAX_PANINI_D]`.
fn parse_panini_d(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|e| format!("{e}"))?;
    let max_d = reco_core::projection::MAX_PANINI_D;
    if v.is_finite() && (0.0..=max_d).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{v} is not in 0.0..={max_d}"))
    }
}

/// Parse a `WIDTHxHEIGHT` string (e.g. `1280x720`, `854x480`) into
/// `(u32, u32)`. Used by `--replay-scale`. Validates YUV420P
/// alignment: width divisible by 4, height even.
fn parse_wxh(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("expected WIDTHxHEIGHT, got {s:?}"))?;
    let w: u32 = w.parse().map_err(|e| format!("invalid width {w:?}: {e}"))?;
    let h: u32 = h
        .parse()
        .map_err(|e| format!("invalid height {h:?}: {e}"))?;
    if w == 0 || h == 0 {
        return Err(format!("dimensions must be > 0, got {w}x{h}"));
    }
    if !w.is_multiple_of(4) {
        return Err(format!(
            "width must be divisible by 4 (pack shader packs 4 pixels per u32 write), got {w}"
        ));
    }
    if !h.is_multiple_of(2) {
        return Err(format!(
            "height must be even (YUV420P chroma subsampling), got {h}"
        ));
    }
    Ok((w, h))
}

#[cfg(feature = "profiling")]
fn command_protected_paths(command: &Commands) -> profiling::ProtectedPaths {
    let mut protected = profiling::ProtectedPaths::default();
    match command {
        Commands::Stitch {
            inputs,
            audio_source,
            commentary,
            calibration,
            output,
            model,
            replay,
            events,
            trajectory,
            panner_config,
            benchmark_json,
            ..
        } => {
            protected.push_source_inputs(inputs);
            if let reco_io::output::AudioMode::External(path) = audio_source {
                if let Some(raw) = path.to_str() {
                    protected.push_ffmpeg_path(raw);
                } else {
                    protected.push_literal(path);
                }
            }
            if let Some(comm) = commentary {
                if let Some(raw) = comm.to_str() {
                    protected.push_ffmpeg_path(raw);
                } else {
                    protected.push_literal(comm);
                }
            }
            protected.push_literal(calibration);
            protected.push_ffmpeg_path(output);
            if let Some(replay) = replay {
                protected.push_ffmpeg_path(replay);
                protected.push_atomic_save_target(reco_io::project::capture_package_manifest_path(
                    std::path::Path::new(replay),
                ));
            }
            if let Some(model) = model {
                protected.push_model(model);
            }
            for opt in [events, trajectory, panner_config, benchmark_json]
                .into_iter()
                .flatten()
            {
                protected.push_literal(opt);
            }
        }
        Commands::Preview {
            inputs,
            calibration,
            ..
        } => {
            protected.push_source_inputs(inputs);
            protected.push_literal(calibration);
            protected.push_atomic_save_target(preview::ADJUSTED_CALIBRATION_PATH);
        }
        #[cfg(feature = "gstreamer")]
        Commands::Camera {
            left_device,
            right_device,
            audio_source,
            commentary,
            calibration,
            output,
            model,
            snapshot_dir,
            replay,
            live_calibrate,
            left_lens_profile,
            right_lens_profile,
            ..
        } => {
            protected.push_literal(left_device);
            protected.push_literal(right_device);
            if let reco_io::output::AudioMode::External(path) = audio_source {
                if let Some(raw) = path.to_str() {
                    protected.push_ffmpeg_path(raw);
                } else {
                    protected.push_literal(path);
                }
            }
            if let Some(comm) = commentary {
                if let Some(raw) = comm.to_str() {
                    protected.push_ffmpeg_path(raw);
                } else {
                    protected.push_literal(comm);
                }
            }
            if *live_calibrate {
                let cal = std::path::Path::new(calibration);
                protected.push_atomic_save_target(cal);
                protected.push_literal(calibrate::review_report_path(cal));
            } else {
                protected.push_literal(calibration);
            }
            protected.push_ffmpeg_path(output);
            if let Some(replay) = replay {
                protected.push_ffmpeg_path(replay);
                protected.push_atomic_save_target(reco_io::project::capture_package_manifest_path(
                    std::path::Path::new(replay),
                ));
            }
            if let Some(dir) = snapshot_dir {
                let dir = std::path::Path::new(dir);
                protected.push_directory(dir);
                protected.push_literal(dir.join(snapshot::SNAPSHOT_FILE));
                protected.push_literal(dir.join(snapshot::SNAPSHOT_TMP_FILE));
            }
            if let Some(model) = model {
                protected.push_model(model);
            }
            for opt in [left_lens_profile, right_lens_profile]
                .into_iter()
                .flatten()
            {
                protected.push_literal(opt);
            }
        }
        Commands::Calibrate(args) => args.collect_protected_paths(&mut protected),
        Commands::Project(args) => args.collect_protected_paths(&mut protected),
        Commands::Info { .. } => {}
    }
    protected
}

fn validate_cli_verbosity(cli: &Cli) -> Result<(), clap::Error> {
    if cli.quiet && cli.verbose > 0 {
        return Err(<Cli as clap::CommandFactory>::command().error(
            clap::error::ErrorKind::ArgumentConflict,
            "the argument '--quiet' cannot be used with '--verbose'",
        ));
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    if let Err(err) = validate_cli_verbosity(&cli) {
        err.exit();
    }

    #[cfg(target_os = "linux")]
    quiet_libva_info_by_default();

    // When profiling is compiled in, attach ChromeLayer alongside the fmt
    // subscriber + log bridge for trace-worthy commands (skipping `reco info`
    // so capability queries never dump trace files into CWD).
    let json_stdout = matches!(cli.command, Commands::Info { json: true })
        || matches!(&cli.command, Commands::Project(p) if p.is_json_stdout());
    let verbosity = LogVerbosity::from_cli(cli.verbose, cli.quiet, json_stdout);
    #[cfg(feature = "profiling")]
    let _profiling_guard = if matches!(cli.command, Commands::Info { .. })
        || matches!(&cli.command, Commands::Project(p) if p.skips_profiling_trace())
    {
        init_tracing(verbosity);
        None
    } else {
        let protected = command_protected_paths(&cli.command);
        Some(profiling::init(verbosity, &protected)?)
    };
    #[cfg(not(feature = "profiling"))]
    init_tracing(verbosity);
    install_panic_hook();
    reco_io::system::raise_open_file_limit(4096);

    if !matches!(cli.command, Commands::Info { .. }) {
        log::info!("{}", format_startup_banner());
    }

    // Set up Ctrl-C handler so stitch can finalize the output file
    let interrupted = Arc::new(AtomicBool::new(false));
    {
        let interrupted = interrupted.clone();
        ctrlc::set_handler(move || {
            if interrupted.load(Ordering::Relaxed) {
                // Second Ctrl-C — force exit
                std::process::exit(1);
            }
            interrupted.store(true, Ordering::Relaxed);
            eprintln!("\nInterrupted — finishing output file...");
        })
        .expect("set Ctrl-C handler");
    }

    match cli.command {
        Commands::Stitch {
            inputs,
            input_layout,
            live_input,
            audio_source,
            audio_cleanup,
            audio_highpass,
            audio_level,
            commentary,
            commentary_gain_db,
            commentary_ducking_db,
            commentary_delay_ms,
            mute_local,
            mute_live,
            audio_delay_ms,
            calibration,
            output,
            stream_url,
            size,
            max_width,
            width,
            height,
            start_time,
            end_time,
            max_frames,
            encoder,
            encoder_device,
            codec,
            bit_depth,
            tone_map,
            color_preset,
            color_match,
            quality,
            blend,
            seam_offset,
            show_seam_line,
            output_projection,
            panini_d,
            panorama_arc,
            panorama_vertical_fov,
            sync_offset_us,
            model,
            detection_interval,
            lookahead,
            lookahead_mode,
            lookahead_memory_bytes,
            tracking,
            quality_value,
            preset,
            container,
            replay,
            replay_scale,
            no_zero_copy,
            cpu,
            events,
            trajectory,
            panner_config,
            panner_preset,
            benchmark_json,
        } => {
            let window = reco_io::ProcessingWindow::from_bounds(start_time, end_time)?;
            let commentary = stitch::input::resolve_commentary(
                commentary,
                commentary_gain_db,
                commentary_ducking_db,
                commentary_delay_ms,
            )
            .map_err(anyhow::Error::msg)?;
            let _sleep_guard = reco_io::system::SleepInhibitor::acquire("Reco CLI export");
            stitch::run_stitch(
                stitch::StitchArgs {
                    inputs: &inputs,
                    input_layout,
                    live_input,
                    audio_source,
                    audio_mute: reco_io::output::AudioMuteControl::new(mute_local, mute_live),
                    audio_delay: audio_delay_ms,
                    audio_cleanup: stitch::input::resolve_audio_cleanup(
                        audio_cleanup,
                        audio_highpass,
                        audio_level,
                    ),
                    commentary,
                    calibration: &calibration,
                    output: &output,
                    stream_url,
                    native_size: matches!(size, Some(OutputSize::Native)),
                    max_width,
                    width,
                    height,
                    blend,
                    seam_offset,
                    show_seam_line,
                    output_projection,
                    panini_d,
                    panorama_arc,
                    panorama_vertical_fov,
                    window,
                    max_frames,
                    encoder_name: encoder,
                    encoder_device,
                    codec: codec.as_deref(),
                    bit_depth,
                    tone_map,
                    color_preset,
                    color_match,
                    quality: &quality,
                    sync_offset_us,
                    model_path: model.as_deref(),
                    detection_interval,
                    lookahead,
                    lookahead_mode,
                    lookahead_memory_bytes,
                    tracking_mode: &tracking,
                    quality_value,
                    preset,
                    container: container.as_deref(),
                    replay_path: replay.as_deref(),
                    replay_scale,
                    no_zero_copy,
                    cpu,
                    events_path: events.as_deref(),
                    trajectory_path: trajectory.as_deref(),
                    panner_config_path: panner_config.as_deref(),
                    panner_preset: panner_preset.as_deref(),
                    benchmark_json_path: benchmark_json.as_deref(),
                },
                &interrupted,
            )
        }

        Commands::Preview {
            inputs,
            input_layout,
            calibration,
            width,
            height,
            sync_offset_us,
            blend,
            rig_tilt,
            color_preset,
            color_match,
        } => {
            const MAX_DIM: u32 = 8192;
            anyhow::ensure!(
                width > 0 && width <= MAX_DIM && height > 0 && height <= MAX_DIM,
                "Preview dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
                width,
                height,
            );
            preview::run_preview(
                &preview::PreviewConfig {
                    inputs: &inputs,
                    input_layout,
                    calibration_path: &calibration,
                    width,
                    height,
                    sync_offset_us,
                    blend_width: blend,
                    rig_tilt_degrees: rig_tilt,
                    color_preset,
                    color_match,
                },
                &interrupted,
            )
        }

        #[cfg(feature = "gstreamer")]
        Commands::Camera {
            left_device,
            right_device,
            calibration,
            output,
            capture_width,
            capture_height,
            capture_fps,
            width,
            height,
            encoder,
            encoder_device,
            codec,
            quality,
            blend,
            max_frames,
            end_time,
            model,
            detection_interval,
            snapshot_dir,
            snapshot_interval,
            lookahead,
            lookahead_memory_bytes,
            quality_value,
            preset,
            container,
            stream_url,
            tracking,
            unconstrained,
            replay,
            replay_scale,
            live_calibrate,
            calibrate_frames,
            left_lens_profile,
            right_lens_profile,
            audio_source,
            audio_cleanup,
            audio_highpass,
            audio_level,
            mute_local,
            mute_live,
            audio_delay_ms,
            commentary,
            commentary_gain_db,
            commentary_ducking_db,
            commentary_delay_ms,
        } => {
            use reco_io::{GstreamerConfig, GstreamerPixelFormat};

            const MAX_DIM: u32 = 8192;
            anyhow::ensure!(
                width > 0 && width <= MAX_DIM && height > 0 && height <= MAX_DIM,
                "Output dimensions {}x{} out of range: width and height must be 1..={MAX_DIM}",
                width,
                height,
            );

            log::info!("Camera capture: {left_device} + {right_device}");

            let cam_config = GstreamerConfig {
                width: capture_width,
                height: capture_height,
                fps: capture_fps,
                left_device,
                right_device,
                pixel_format: GstreamerPixelFormat::Auto,
                synchronization: None,
            };

            if live_calibrate {
                return camera::run_live_calibrate(
                    cam_config,
                    &calibration,
                    calibrate_frames,
                    left_lens_profile.as_deref(),
                    right_lens_profile.as_deref(),
                    &interrupted,
                );
            }

            let commentary = stitch::input::resolve_commentary(
                commentary,
                commentary_gain_db,
                commentary_ducking_db,
                commentary_delay_ms,
            )
            .map_err(anyhow::Error::msg)?;

            camera::run_camera(
                camera::CameraRunConfig {
                    cam_config,
                    calibration: &calibration,
                    output: &output,
                    width,
                    height,
                    blend,
                    encoder_name: encoder,
                    encoder_device,
                    codec: codec.as_deref(),
                    quality: &quality,
                    end_time,
                    max_frames,
                    model_path: model.as_deref(),
                    detection_interval,
                    snapshot_dir: snapshot_dir.as_deref(),
                    snapshot_interval,
                    lookahead,
                    lookahead_memory_bytes,
                    quality_value,
                    preset,
                    container: container.as_deref(),
                    tracking: &tracking,
                    unconstrained,
                    replay_path: replay.as_deref(),
                    replay_scale,
                    stream_url: stream_url.as_deref(),
                    audio_source,
                    audio_mute: reco_io::output::AudioMuteControl::new(mute_local, mute_live),
                    audio_delay: audio_delay_ms,
                    audio_cleanup: stitch::input::resolve_audio_cleanup(
                        audio_cleanup,
                        audio_highpass,
                        audio_level,
                    ),
                    commentary,
                    use_nvmm: reco_io::source::is_tegra(),
                },
                &interrupted,
            )
        }

        Commands::Calibrate(args) => {
            let _sleep_guard = reco_io::system::SleepInhibitor::acquire("Reco CLI calibration");
            calibrate::run_calibrate(args, &interrupted)
        }

        Commands::Project(args) => {
            let _sleep_guard = match &args.command {
                project::ProjectCommand::Stitch(_) => Some(
                    reco_io::system::SleepInhibitor::acquire("Reco CLI project export"),
                ),
                _ => None,
            };
            project::run_project(args, &interrupted)
        }

        Commands::Info { json } => info::run_info(json),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracking_mode_rejects_unknown_values_before_startup() {
        let commands: &[&[&str]] = &[
            &[
                "reco",
                "stitch",
                "left.mp4",
                "right.mp4",
                "-c",
                "match.json",
                "--tracking",
            ],
            #[cfg(feature = "gstreamer")]
            &[
                "reco",
                "camera",
                "--left-device",
                "0",
                "--right-device",
                "1",
                "-c",
                "match.json",
                "-o",
                "out.mp4",
                "--tracking",
            ],
        ];
        for &args in commands {
            for mode in ["field", "ball", "sweep"] {
                assert!(Cli::try_parse_from(args.iter().copied().chain([mode])).is_ok());
            }
            assert!(Cli::try_parse_from(args.iter().copied().chain(["bal"])).is_err());
        }
    }

    #[test]
    fn preview_accepts_calibrated_input_lists() {
        assert!(Cli::try_parse_from(["reco", "preview", "-c", "cal.json"]).is_err());
        for paths in [
            vec!["panorama.mp4"],
            vec!["left1.mp4;left2.mp4", "right.mp4"],
        ] {
            let parsed = Cli::try_parse_from(
                ["reco", "preview"]
                    .into_iter()
                    .chain(paths.iter().copied())
                    .chain(["-c", "cal.json"]),
            )
            .unwrap();
            let Commands::Preview { inputs, .. } = parsed.command else {
                panic!("wrong command")
            };
            assert_eq!(inputs, paths);
        }
    }

    #[test]
    fn encoder_device_requires_a_named_encoder() {
        assert!(
            Cli::try_parse_from([
                "reco",
                "stitch",
                "left.mp4",
                "right.mp4",
                "-c",
                "match.json",
                "--encoder-device",
                "/dev/dri/renderD129",
            ])
            .is_err()
        );
        let parsed = Cli::try_parse_from([
            "reco",
            "stitch",
            "left.mp4",
            "right.mp4",
            "-c",
            "match.json",
            "--encoder",
            "hevc_vaapi",
            "--encoder-device",
            "/dev/dri/renderD129",
        ])
        .unwrap();
        let Commands::Stitch {
            codec,
            encoder_device,
            ..
        } = parsed.command
        else {
            panic!("wrong command");
        };
        assert_eq!(
            codec, None,
            "an omitted codec must not conflict with the named encoder"
        );
        assert_eq!(encoder_device.as_deref(), Some("/dev/dri/renderD129"));
    }

    #[test]
    fn panorama_cli_requires_both_extents() {
        let base = [
            "reco",
            "stitch",
            "left.mp4",
            "right.mp4",
            "-c",
            "match.json",
        ];
        for flag in ["--panorama-arc", "--panorama-vertical-fov"] {
            assert!(Cli::try_parse_from(base.into_iter().chain([flag, "90"])).is_err());
        }
        let parsed = Cli::try_parse_from(base.into_iter().chain([
            "--panorama-arc",
            "240",
            "--panorama-vertical-fov",
            "110",
        ]))
        .unwrap();
        let Commands::Stitch {
            panorama_arc,
            panorama_vertical_fov,
            ..
        } = parsed.command
        else {
            panic!("wrong command");
        };
        assert_eq!(panorama_arc, Some(240.0));
        assert_eq!(panorama_vertical_fov, Some(110.0));
    }

    #[cfg(feature = "gstreamer")]
    #[test]
    fn capture_commands_reject_zero_capture_fps_before_startup() {
        let args = [
            "reco",
            "camera",
            "--left-device",
            "0",
            "--right-device",
            "1",
            "-c",
            "match.json",
            "-o",
            "out.mp4",
            "--capture-fps",
        ];
        assert!(Cli::try_parse_from(args.iter().copied().chain(["0"])).is_err());
        assert!(Cli::try_parse_from(args.iter().copied().chain(["1"])).is_ok());
    }

    #[test]
    fn stitch_cli_parses_seam_offset_and_debug_line() {
        let base = [
            "reco",
            "stitch",
            "left.mp4",
            "right.mp4",
            "-c",
            "match.json",
        ];
        for bad in ["-0.80", "0.80", "NaN", "inf"] {
            assert!(
                Cli::try_parse_from(base.into_iter().chain(["--seam-offset", bad])).is_err(),
                "expected --seam-offset {bad} to fail"
            );
        }
        let parsed = Cli::try_parse_from(base.into_iter().chain([
            "--seam-offset",
            "-0.15",
            "--show-seam-line",
        ]))
        .unwrap();
        let Commands::Stitch {
            seam_offset,
            show_seam_line,
            ..
        } = parsed.command
        else {
            panic!("wrong command");
        };
        assert_eq!(seam_offset, Some(-0.15));
        assert!(show_seam_line);
    }

    #[test]
    fn stitch_cli_native_size_and_max_width_validation() {
        let base = [
            "reco",
            "stitch",
            "left.mp4",
            "right.mp4",
            "-c",
            "match.json",
        ];

        // Valid: --size native alone.
        let parsed = Cli::try_parse_from(base.into_iter().chain(["--size", "native"])).unwrap();
        let Commands::Stitch {
            size,
            max_width,
            width,
            height,
            ..
        } = parsed.command
        else {
            panic!("wrong command");
        };
        assert_eq!(size, Some(OutputSize::Native));
        assert_eq!(max_width, None);
        assert_eq!(width, None);
        assert_eq!(height, None);

        // Valid: --size native --max-width 5760.
        let parsed = Cli::try_parse_from(base.into_iter().chain([
            "--size",
            "native",
            "--max-width",
            "5760",
        ]))
        .unwrap();
        let Commands::Stitch {
            size, max_width, ..
        } = parsed.command
        else {
            panic!("wrong command");
        };
        assert_eq!(size, Some(OutputSize::Native));
        assert_eq!(max_width, Some(5760));

        // Reject invalid/conflicting combinations before startup.
        for bad_args in [
            vec!["--size", "native", "--width", "1920"],
            vec!["--size", "native", "--height", "1080"],
            vec!["--max-width", "4096"],
            vec!["--size", "native", "--max-width", "0"],
            vec!["--size", "native", "--max-width", "1"],
            vec!["--size", "native", "--model", "ball.onnx"],
            vec!["--size", "native", "--trajectory", "track.csv"],
            vec![
                "--size",
                "native",
                "--panorama-arc",
                "180",
                "--panorama-vertical-fov",
                "90",
            ],
            vec!["--size", "custom"],
        ] {
            assert!(
                Cli::try_parse_from(base.into_iter().chain(bad_args.iter().copied())).is_err(),
                "expected CLI args {bad_args:?} to be rejected"
            );
        }
    }

    #[test]
    fn max_frames_rejects_zero_and_accepts_positive_values() {
        let stitch_base = [
            "reco",
            "stitch",
            "left.mp4",
            "right.mp4",
            "-c",
            "match.json",
            "--max-frames",
        ];
        assert!(Cli::try_parse_from(stitch_base.into_iter().chain(["0"])).is_err());
        let parsed = Cli::try_parse_from(stitch_base.into_iter().chain(["1"])).unwrap();
        let Commands::Stitch { max_frames, .. } = parsed.command else {
            panic!("wrong command");
        };
        assert_eq!(max_frames, Some(1));

        #[cfg(feature = "gstreamer")]
        {
            let camera_base = [
                "reco",
                "camera",
                "--left-device",
                "0",
                "--right-device",
                "1",
                "-c",
                "match.json",
                "-o",
                "out.mp4",
                "--max-frames",
            ];
            assert!(Cli::try_parse_from(camera_base.into_iter().chain(["0"])).is_err());
            assert!(Cli::try_parse_from(camera_base.into_iter().chain(["1"])).is_ok());
        }
    }

    #[test]
    fn sync_offset_ms_enforces_range_bounds() {
        for cmd in ["stitch", "preview"] {
            let base = ["reco", cmd, "left.mp4", "right.mp4", "-c", "match.json"];
            for bad in ["3600001", "-3600001", "NaN", "inf", "abc"] {
                assert!(
                    Cli::try_parse_from(base.into_iter().chain(["--sync-offset-ms", bad])).is_err(),
                    "expected {cmd} --sync-offset-ms {bad} to be rejected"
                );
            }
            for (raw, expected_us) in [
                ("-3600000", -3_600_000_000),
                ("-16.667", -16_667),
                ("1024.9995", 1_025_000),
                ("0", 0),
                ("250.5", 250_500),
                ("3600000", 3_600_000_000),
            ] {
                let parsed =
                    Cli::try_parse_from(base.into_iter().chain(["--sync-offset-ms", raw])).unwrap();
                let actual = match parsed.command {
                    Commands::Stitch { sync_offset_us, .. }
                    | Commands::Preview { sync_offset_us, .. } => sync_offset_us,
                    _ => panic!("wrong command"),
                };
                assert_eq!(actual, Some(expected_us), "{cmd} --sync-offset-ms {raw}");
            }
        }
    }

    #[test]
    fn color_preset_parses_all_variants_and_rejects_invalid_values() {
        use reco_core::render::color::ColorGradePreset;

        for cmd in ["stitch", "preview"] {
            let base = ["reco", cmd, "left.mp4", "right.mp4", "-c", "match.json"];
            let default_parsed = Cli::try_parse_from(base).unwrap();
            let default_preset = match default_parsed.command {
                Commands::Stitch { color_preset, .. } | Commands::Preview { color_preset, .. } => {
                    color_preset
                }
                _ => panic!("wrong command"),
            };
            assert_eq!(default_preset, ColorGradePreset::None);

            for &preset in ColorGradePreset::all() {
                let parsed = Cli::try_parse_from(
                    base.into_iter().chain(["--color-preset", preset.as_str()]),
                )
                .unwrap();
                let actual = match parsed.command {
                    Commands::Stitch { color_preset, .. }
                    | Commands::Preview { color_preset, .. } => color_preset,
                    _ => panic!("wrong command"),
                };
                assert_eq!(actual, preset);
            }

            for bad in [
                "sunny",
                "harsh-sun",
                "night",
                "indoor",
                "balanced",
                "Dramatic",
                "",
            ] {
                assert!(
                    Cli::try_parse_from(base.into_iter().chain(["--color-preset", bad])).is_err(),
                    "expected {cmd} --color-preset {bad:?} to be rejected"
                );
            }
        }
    }

    #[test]
    fn color_match_parses_all_variants_and_rejects_invalid_values() {
        use reco_core::render::color::ColorMatchMode;

        for cmd in ["stitch", "preview"] {
            let base = ["reco", cmd, "left.mp4", "right.mp4", "-c", "match.json"];
            let default_parsed = Cli::try_parse_from(base).unwrap();
            let default_mode = match default_parsed.command {
                Commands::Stitch { color_match, .. } | Commands::Preview { color_match, .. } => {
                    color_match
                }
                _ => panic!("wrong command"),
            };
            assert_eq!(default_mode, ColorMatchMode::Off);

            for &mode in ColorMatchMode::all() {
                let parsed =
                    Cli::try_parse_from(base.into_iter().chain(["--color-match", mode.as_str()]))
                        .unwrap();
                let actual = match parsed.command {
                    Commands::Stitch { color_match, .. }
                    | Commands::Preview { color_match, .. } => color_match,
                    _ => panic!("wrong command"),
                };
                assert_eq!(actual, mode);
            }

            for bad in ["on", "Auto", "manual", ""] {
                assert!(
                    Cli::try_parse_from(base.into_iter().chain(["--color-match", bad])).is_err(),
                    "expected {cmd} --color-match {bad:?} to be rejected"
                );
            }
        }
    }

    #[test]
    fn verbosity_flags_parse_globally_and_reject_conflicts() {
        let base = [
            "reco",
            "stitch",
            "left.mp4",
            "right.mp4",
            "-c",
            "match.json",
        ];

        let default = Cli::try_parse_from(base).unwrap();
        assert_eq!(default.verbose, 0);
        assert!(!default.quiet);
        assert_eq!(
            LogVerbosity::from_cli(default.verbose, default.quiet, false),
            LogVerbosity::Default
        );

        let before = Cli::try_parse_from([
            "reco",
            "-v",
            "stitch",
            "left.mp4",
            "right.mp4",
            "-c",
            "match.json",
        ])
        .unwrap();
        assert_eq!(before.verbose, 1);
        assert_eq!(
            LogVerbosity::from_cli(before.verbose, before.quiet, false),
            LogVerbosity::Debug
        );

        let after_vv = Cli::try_parse_from(base.into_iter().chain(["-vv"])).unwrap();
        assert_eq!(after_vv.verbose, 2);
        assert_eq!(
            LogVerbosity::from_cli(after_vv.verbose, after_vv.quiet, false),
            LogVerbosity::Trace
        );

        let quiet = Cli::try_parse_from(base.into_iter().chain(["--quiet"])).unwrap();
        assert!(quiet.quiet);
        assert_eq!(
            LogVerbosity::from_cli(quiet.verbose, quiet.quiet, false),
            LogVerbosity::Quiet
        );

        let info_json = Cli::try_parse_from(["reco", "info", "--json"]).unwrap();
        assert_eq!(
            LogVerbosity::from_cli(info_json.verbose, info_json.quiet, true),
            LogVerbosity::Quiet
        );
        let info_json_verbose = Cli::try_parse_from(["reco", "-v", "info", "--json"]).unwrap();
        assert_eq!(
            LogVerbosity::from_cli(info_json_verbose.verbose, info_json_verbose.quiet, true),
            LogVerbosity::Debug
        );

        assert!(Cli::try_parse_from(["reco", "-v", "-q", "info"]).is_err());
        assert!(Cli::try_parse_from(base.into_iter().chain(["-v", "-q"])).is_err());
        for split in [["reco", "-q", "info", "-v"], ["reco", "-v", "info", "-q"]] {
            let parsed = Cli::try_parse_from(split).unwrap();
            assert!(
                validate_cli_verbosity(&parsed).is_err(),
                "expected split conflict rejection for {split:?}"
            );
        }
    }

    #[test]
    fn logging_subprocess_helper() {
        let Ok(mode) = std::env::var("RECO_CLI_LOG_TEST_MODE") else {
            return;
        };
        match mode.as_str() {
            "default" => {
                init_tracing(LogVerbosity::Default);
                assert_eq!(log::max_level(), log::LevelFilter::Info);
                log::info!("cli_info_marker");
                log::debug!("cli_debug_marker");
                log::info!(target: "wgpu_core", "wgpu_core_info_marker");
                log::info!("{}", format_startup_banner());
            }
            "verbose" => {
                init_tracing(LogVerbosity::Debug);
                assert_eq!(log::max_level(), log::LevelFilter::Debug);
                log::debug!("cli_debug_marker");
                log::info!(target: "wgpu_hal", "wgpu_hal_info_marker");
            }
            "quiet" => {
                init_tracing(LogVerbosity::Quiet);
                assert_eq!(log::max_level(), log::LevelFilter::Warn);
                log::info!("cli_info_marker");
                log::warn!("cli_warn_marker");
            }
            "rust_log_override" => {
                init_tracing(LogVerbosity::Quiet);
                assert_eq!(log::max_level(), log::LevelFilter::Trace);
            }
            "panic_hook" => {
                init_tracing(LogVerbosity::Default);
                install_panic_hook();
                let res = std::thread::Builder::new()
                    .name("panic-test-worker".into())
                    .spawn(|| panic!("boom-cli-panic"))
                    .unwrap()
                    .join();
                assert!(res.is_err());
            }
            other => panic!("unknown test mode: {other}"),
        }
    }

    #[test]
    fn logging_fastpath_stderr_and_panic_hook() {
        let run = |mode: &str, rust_log: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", "tests::logging_subprocess_helper", "--nocapture"])
                .env("RECO_CLI_LOG_TEST_MODE", mode)
                .env_remove("RUST_LOG");
            if let Some(level) = rust_log {
                cmd.env("RUST_LOG", level);
            }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "{mode} failed: {out:?}");
            (
                String::from_utf8_lossy(&out.stdout).into_owned(),
                String::from_utf8_lossy(&out.stderr).into_owned(),
            )
        };

        let (stdout, stderr) = run("default", None);
        assert!(stderr.contains("cli_info_marker"), "stderr: {stderr}");
        assert!(
            stderr.contains(&format!("Reco CLI v{}", env!("CARGO_PKG_VERSION"))),
            "missing startup banner: {stderr}"
        );
        assert!(
            !stdout.contains("cli_info_marker"),
            "logs leaked to stdout: {stdout}"
        );
        assert!(!stderr.contains("cli_debug_marker"), "stderr: {stderr}");
        assert!(
            !stderr.contains("wgpu_core_info_marker"),
            "stderr: {stderr}"
        );

        let (stdout, stderr) = run("verbose", None);
        assert!(stderr.contains("cli_debug_marker"), "stderr: {stderr}");
        assert!(
            !stdout.contains("cli_debug_marker"),
            "debug logs leaked to stdout: {stdout}"
        );
        assert!(!stderr.contains("wgpu_hal_info_marker"), "stderr: {stderr}");

        let (_, stderr) = run("quiet", None);
        assert!(stderr.contains("cli_warn_marker"), "stderr: {stderr}");
        assert!(!stderr.contains("cli_info_marker"), "stderr: {stderr}");

        let _ = run("rust_log_override", Some("trace"));

        let (_, stderr) = run("panic_hook", None);
        assert!(stderr.contains("panic-test-worker"), "stderr: {stderr}");
        assert!(stderr.contains("boom-cli-panic"), "stderr: {stderr}");
        assert!(stderr.contains("backtrace"), "stderr: {stderr}");
        assert!(
            stderr.contains("0:"),
            "missing captured backtrace frame in stderr: {stderr}"
        );
    }
}
