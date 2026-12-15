//! Privacy-safe export benchmark reports.
//!
//! [`ExportBenchmarkReport`] combines [`reco_core::telemetry::ExportReport`] with host,
//! media, and encoder metadata for CLI/JSON export or clipboard sharing ("Copy benchmark").
//! The schema carries no paths, URLs, stream keys, sink names, raw errors, or logs;
//! model filenames are reduced via [`classify_model_family`].

use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;

#[cfg(feature = "ffmpeg")]
use reco_core::render::color::{
    ColorTransfer, OutputColorMode, ToneMapOperator, YuvColor, YuvMatrix,
};
use reco_core::session::RunCompletion;
use reco_core::telemetry::{
    ExportReport, ExportStageTimings, GpuTimestampReport, PipelineBottleneck, SessionHealthStatus,
    StageTimingStats, UpstreamDecodeStats, classify_model_family,
};
use serde::Serialize;

#[cfg(feature = "ffmpeg")]
use crate::output::{BitDepth, Container, Quality};

/// Schema version for [`ExportBenchmarkReport`].
pub const BENCHMARK_REPORT_SCHEMA_VERSION: u32 = 1;

/// Host hardware and runtime metadata (no usernames or hostnames).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchmarkSystem {
    /// Reco package version (with optional short build commit hash).
    pub reco_version: String,
    /// Operating system identifier (`linux`, `macos`, `windows`, ...).
    pub os: String,
    /// CPU architecture (`x86_64`, `aarch64`, ...).
    pub arch: String,
    /// CPU model string from OS hardware tables, if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_model: Option<String>,
    /// Logical CPU threads available to the process.
    pub cpu_logical_cores: usize,
    /// Total installed system RAM in GiB (rounded to 0.1 GiB), if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_gib: Option<f64>,
    /// Active GPU adapter name or `"software (CPU)"`.
    pub gpu_name: String,
    /// Active GPU graphics backend, if GPU rendering is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_backend: Option<String>,
    /// Active GPU driver info string, if reported by the adapter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_driver: Option<String>,
}

/// Input media summary (no paths, URLs, or stream identifiers).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchmarkInput {
    /// Logical camera count consumed by the stitch projection.
    pub camera_count: usize,
    /// Per-stream input resolutions `(width, height)`.
    pub resolutions: Vec<(u32, u32)>,
    /// Nominal input frame rate (fps).
    pub fps: f64,
    /// Uniform input sample bit depth (`8` or `10`), omitted when cameras have mixed bit depths.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bit_depth: Option<u8>,
    /// Per-stream input sample bit depths when cameras mix 8-bit and 10-bit streams.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bit_depths: Option<Vec<u8>>,
    /// Active decode path label.
    pub decode_mode: String,
    /// Input colour space and transfer label.
    pub color_space: String,
}

/// Output encoding summary (no paths, URLs, or metadata comments).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchmarkOutput {
    /// Encoded output width in pixels.
    pub width: u32,
    /// Encoded output height in pixels.
    pub height: u32,
    /// Output video codec label (`"H.264"`, `"HEVC"`, `"AV1"`).
    pub codec: String,
    /// Active FFmpeg encoder name.
    pub encoder: String,
    /// Resolved FFmpeg encoder preset token, if set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Resolved quality setting (`"fast"`, `"balanced"`, `"high"`, or `"value(N)"`).
    pub quality: String,
    /// Output sample bit depth (`8` or `10`).
    pub bit_depth: u8,
    /// Output colour mode.
    pub color_mode: String,
    /// Output container format (`"mp4"`, `"fmp4"`, `"mkv"`, `"mov"`, `"flv"`).
    pub container: String,
    /// Output file size in MiB when writing a local file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_size_mib: Option<f64>,
    /// Output file rate in MB per minute of rendered video when writing a local file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mb_per_min: Option<f64>,
    /// Job completion status (`completed` or `cancelled`).
    pub completion: RunCompletion,
}

/// AI detection and tracking summary (never carries model paths or filenames).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchmarkAi {
    /// Active detector backend.
    pub detector_backend: String,
    /// Resolved inference execution provider.
    pub execution_provider: String,
    /// Allowlisted model family (`"yolo26s"`, `"yolo11n"`, ..., or `"custom"`).
    pub model_class: String,
    /// Configured detection cadence (`1` = every frame).
    pub detection_interval: u64,
    /// Configured lookahead buffer depth in seconds.
    pub lookahead_secs: f64,
    /// Number of rendered frames on which detection ran.
    pub detection_invocations: u64,
    /// Mean mapped detections per rendered output frame.
    pub detections_per_frame: f64,
    /// Percentage of rendered frames with an active ball track.
    pub ball_presence_pct: f64,
}

/// Full-session clocks, throughput, per-stage latency, worker load, and bottleneck summary.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BenchmarkPerformance {
    /// Total frames acquired from the source.
    pub frames_acquired: u64,
    /// Total output frames rendered through the pipeline.
    pub frames_rendered: u64,
    /// Acquired frames buffered in lookahead that were discarded before rendering.
    pub frames_discarded_lookahead: u64,
    /// Total frames submitted to the primary output sink.
    pub frames_submitted: u64,
    /// Total frames consumed by the primary output sink.
    pub frames_consumed: u64,
    /// Total frames dropped across all sinks.
    pub frames_dropped: u64,
    /// Rendered video content duration in seconds (`frames_rendered / input.fps`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_duration_s: Option<f64>,
    /// Setup phase wall time (ms).
    pub setup_ms: f64,
    /// Active export frame-loop wall time (ms).
    pub run_ms: f64,
    /// Finalization phase wall time (ms).
    pub finalize_ms: f64,
    /// End-to-end job wall time (ms): `setup_ms + run_ms + finalize_ms`.
    pub wall_ms: f64,
    /// Time from run start to the first completed output frame (ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_output_ms: Option<f64>,
    /// Active processing throughput (`frames_rendered / (run_ms / 1000.0)`).
    pub run_fps: f64,
    /// End-to-end throughput (`frames_rendered / (wall_ms / 1000.0)`).
    pub wall_fps: f64,
    /// Active export speed relative to real time (`run_fps / input.fps`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_realtime_multiplier: Option<f64>,
    /// End-to-end speed relative to real time (`wall_fps / input.fps`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall_realtime_multiplier: Option<f64>,
    /// Full-session per-stage timing statistics.
    pub stages: ExportStageTimings,
    /// Full-session overlapped encoder worker consume stats (excluding pacing).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encode_worker: Option<StageTimingStats>,
    /// Total genuine unpaced backpressure stalls across all sinks.
    pub backpressure_stalls: u64,
    /// Cumulative genuine unpaced backpressure duration (ms).
    pub backpressure_ms: f64,
    /// Cumulative intentional pacing wait duration (ms).
    pub pacing_wait_ms: f64,
    /// Total raw blocking wait stalls (backpressure + pacing).
    pub raw_blocked_stalls: u64,
    /// Total raw blocking wait duration (ms).
    pub raw_blocked_ms: f64,
    /// Evidence-based full-session primary throughput limiter.
    pub bottleneck: PipelineBottleneck,
    /// Overall session health classification.
    pub health_status: SessionHealthStatus,
    /// Whether primary recording sinks completed with zero drops or failures.
    pub recording_unaffected: bool,
    /// Total frames exceeding the nominal frame-period budget.
    pub deadline_misses: u64,
    /// Whether real-time frame-period deadline enforcement was active.
    pub realtime_deadline: bool,
    /// Fixed structural pipeline delay in frames (`lookahead + delivery_ring`).
    pub pipeline_delay_frames: u32,
    /// Fixed structural pipeline delay in milliseconds.
    pub pipeline_delay_ms: f64,
    /// Optional GPU pass timestamp coverage (populated under `profiling`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_timestamps: Option<GpuTimestampReport>,
    /// Optional cumulative upstream decode, transfer, and conversion counters from the source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upstream: Option<UpstreamDecodeStats>,
}

/// Privacy-safe export benchmark report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExportBenchmarkReport {
    /// Schema version (`BENCHMARK_REPORT_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Host hardware and GPU description.
    pub system: BenchmarkSystem,
    /// Input media summary.
    pub input: BenchmarkInput,
    /// Output encoding summary.
    pub output: BenchmarkOutput,
    /// AI detection summary when detection was active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ai: Option<BenchmarkAi>,
    /// Full-session clocks, throughput, per-stage latency, and bottleneck evidence.
    pub performance: BenchmarkPerformance,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct JobClocks {
    pub(crate) setup: Duration,
    pub(crate) run: Duration,
    pub(crate) finalize: Duration,
    pub(crate) wall: Duration,
}

#[cfg(feature = "ffmpeg")]
impl BenchmarkOutput {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_stitch(
        width: u32,
        height: u32,
        codec: String,
        encoder: String,
        preset: Option<String>,
        quality: Quality,
        bit_depth: BitDepth,
        color_mode: String,
        container: Container,
        completion: RunCompletion,
    ) -> Self {
        Self {
            width,
            height,
            codec,
            encoder,
            preset,
            quality: match quality {
                Quality::Preset(p) => p.to_string(),
                Quality::Value(v) => format!("value({v})"),
            },
            bit_depth: if bit_depth == BitDepth::Ten { 10 } else { 8 },
            color_mode,
            container: match container {
                Container::Mp4 => "mp4",
                Container::Mp4Fragmented => "fmp4",
                Container::Mkv => "mkv",
                Container::Mov => "mov",
                Container::Flv => "flv",
            }
            .into(),
            file_size_mib: None,
            mb_per_min: None,
            completion,
        }
    }
}

impl ExportBenchmarkReport {
    #[cfg_attr(not(any(feature = "ffmpeg", test)), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_export_report(
        r: &ExportReport,
        clocks: JobClocks,
        input: BenchmarkInput,
        mut output: BenchmarkOutput,
        gpu_backend: Option<&str>,
        gpu_driver: Option<&str>,
        output_file_bytes: Option<u64>,
        lookahead_secs: f64,
    ) -> Self {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let setup_ms = ms(clocks.setup);
        let run_ms = if clocks.run.is_zero() {
            r.run_ms
        } else {
            ms(clocks.run)
        };
        let finalize_ms = if clocks.finalize.is_zero() {
            r.finalize_ms
        } else {
            ms(clocks.finalize)
        };
        let wall_ms = ms(clocks.wall).max(setup_ms + run_ms + finalize_ms);
        let frames = r.frames_rendered;
        let rate = |t: f64| {
            if t > 0.0 {
                frames as f64 / (t / 1e3)
            } else {
                0.0
            }
        };
        let (run_fps, wall_fps) = (rate(run_ms), rate(wall_ms));
        let valid_fps = (input.fps.is_finite() && input.fps > 0.0).then_some(input.fps);
        let content_duration_s = valid_fps.map(|f| frames as f64 / f);
        output.preset = output.preset.as_deref().and_then(non_empty).map(Into::into);
        if let Some(bytes) = output_file_bytes {
            output.file_size_mib = Some(bytes as f64 / (1024.0 * 1024.0));
            output.mb_per_min = content_duration_s
                .filter(|&d| d > 0.0)
                .map(|d| (bytes as f64 / 1e6) / (d / 60.0));
        }
        let lbl = |o: &Option<String>| o.as_deref().and_then(non_empty).unwrap_or("unknown").into();
        let ai = r
            .detector_name
            .as_ref()
            .or(r.execution_provider.as_ref())
            .map(|_| BenchmarkAi {
                detector_backend: lbl(&r.detector_name),
                execution_provider: lbl(&r.execution_provider),
                model_class: r
                    .model_class
                    .as_deref()
                    .map_or("custom", |p| classify_model_family(Path::new(p)))
                    .into(),
                detection_interval: r.detection_interval,
                lookahead_secs: lookahead_secs.max(0.0),
                detection_invocations: r.detection_invocations,
                detections_per_frame: r.detections_per_frame,
                ball_presence_pct: r.ball_presence_pct,
            });
        Self {
            schema_version: BENCHMARK_REPORT_SCHEMA_VERSION,
            system: collect_host_system(&r.gpu_name, gpu_backend, gpu_driver),
            input,
            output,
            ai,
            performance: BenchmarkPerformance {
                frames_acquired: r.frames_acquired,
                frames_rendered: frames,
                frames_discarded_lookahead: r.frames_discarded_lookahead,
                frames_submitted: r.frames_submitted,
                frames_consumed: r.frames_consumed,
                frames_dropped: r.frames_dropped,
                content_duration_s,
                setup_ms,
                run_ms,
                finalize_ms,
                wall_ms,
                first_output_ms: r.first_output_ms,
                run_fps,
                wall_fps,
                run_realtime_multiplier: valid_fps.map(|f| run_fps / f),
                wall_realtime_multiplier: valid_fps.map(|f| wall_fps / f),
                stages: r.stages.clone(),
                encode_worker: r.encode_worker.clone(),
                backpressure_stalls: r.backpressure_stalls,
                backpressure_ms: r.backpressure_ms,
                pacing_wait_ms: r.pacing_wait_ms,
                raw_blocked_stalls: r.raw_blocked_stalls,
                raw_blocked_ms: r.raw_blocked_ms,
                bottleneck: r.bottleneck,
                health_status: r.health.status,
                recording_unaffected: r.health.recording_unaffected,
                deadline_misses: r.health.deadline_misses,
                realtime_deadline: r.realtime_deadline,
                pipeline_delay_frames: r.pipeline_delay_frames,
                pipeline_delay_ms: r.pipeline_delay_ms,
                gpu_timestamps: r.gpu_timestamps,
                upstream: r.upstream.filter(|u| u.frames_decoded > 0),
            },
        }
    }

    /// Format a concise, forum-ready, privacy-safe plain-text benchmark summary
    /// for terminal output or local clipboard copy ("Copy benchmark").
    pub fn to_shareable_text(&self) -> String {
        let mut s = String::with_capacity(512);
        macro_rules! put {
            ($($t:tt)*) => {{
                let _ = write!(s, $($t)*);
            }};
        }
        let (sys, inp, o, p) = (&self.system, &self.input, &self.output, &self.performance);
        put!(
            "Reco Export Benchmark (v{})\nSystem:      {}/{}",
            sys.reco_version,
            sys.os,
            sys.arch
        );
        match (&sys.cpu_model, sys.cpu_logical_cores) {
            (Some(c), n) => put!(" | {c} ({n} threads)"),
            (None, n) if n > 0 => put!(" | {n} threads"),
            _ => {}
        }
        if let Some(r) = sys.ram_gib {
            put!(" | {r:.1} GiB RAM");
        }
        put!("\nGPU:         {}", sys.gpu_name);
        if let Some(be) = &sys.gpu_backend {
            match sys.gpu_driver.as_deref().and_then(non_empty) {
                Some(d) => put!(" ({be}, driver {d})"),
                None => put!(" ({be})"),
            }
        }
        let res = format_resolutions(inp.camera_count, &inp.resolutions);
        let depth = match (inp.bit_depth, inp.bit_depths.as_deref()) {
            (Some(d), _) => format!("{d}-bit"),
            (None, Some(ds)) if !ds.is_empty() => {
                let parts: Vec<String> = ds.iter().map(u8::to_string).collect();
                format!("mixed {}-bit", parts.join("/"))
            }
            (None, _) => "mixed-bit".to_string(),
        };
        let (fps, ics, idm) = (inp.fps, &inp.color_space, &inp.decode_mode);
        put!("\nInput:       {res} @ {fps:.2} fps | {depth} {ics} | {idm}");
        put!(
            "\nOutput:      {}x{} {} ({}",
            o.width,
            o.height,
            o.codec,
            o.encoder
        );
        if let Some(pr) = &o.preset {
            put!(", preset={pr}");
        }
        put!(
            ", quality={}, {}-bit, {}, {})",
            o.quality,
            o.bit_depth,
            o.color_mode,
            o.container
        );
        if let Some(m) = o.file_size_mib {
            put!(" | {m:.1} MiB");
            if let Some(r) = o.mb_per_min {
                put!(" ({r:.1} MB/min)");
            }
        }
        let comp = if o.completion == RunCompletion::Completed {
            "completed"
        } else {
            "cancelled"
        };
        put!(" | {comp}\n");
        if let Some(ai) = &self.ai {
            let (db, ep, mc) = (
                &ai.detector_backend,
                &ai.execution_provider,
                &ai.model_class,
            );
            put!(
                "AI:          {db} ({ep}) | model={mc} | interval={} | lookahead={:.1}s",
                ai.detection_interval,
                ai.lookahead_secs
            );
            if ai.detection_invocations > 0 {
                put!(
                    " | {} runs ({:.1} det/f, ball {:.0}%)",
                    ai.detection_invocations,
                    ai.detections_per_frame,
                    ai.ball_presence_pct
                );
            }
            s.push('\n');
        }
        put!("Timing:      {} frames", p.frames_rendered);
        if let Some(d) = p.content_duration_s {
            put!(" ({d:.1}s content)");
        }
        let (ws, ss, rs, fs) = (
            p.wall_ms / 1e3,
            p.setup_ms / 1e3,
            p.run_ms / 1e3,
            p.finalize_ms / 1e3,
        );
        put!(" | wall {ws:.2}s (setup {ss:.2}s, export {rs:.2}s, finalize {fs:.2}s");
        if let Some(f) = p.first_output_ms {
            put!("; first frame {f:.1} ms");
        }
        s.push_str(")\n");
        if p.frames_acquired != p.frames_rendered
            || (p.frames_submitted > 0 && p.frames_consumed != p.frames_rendered)
        {
            let (a, r, u, c, d) = (
                p.frames_acquired,
                p.frames_rendered,
                p.frames_submitted,
                p.frames_consumed,
                p.frames_dropped,
            );
            put!("Frames:      acquired={a} rendered={r} submitted={u} consumed={c} dropped={d}\n");
        }
        put!("Throughput:  {:.1} export fps", p.run_fps);
        if let Some(v) = p.run_realtime_multiplier {
            put!(" ({v:.2}x RT)");
        }
        put!(" | {:.1} wall fps", p.wall_fps);
        if let Some(v) = p.wall_realtime_multiplier {
            put!(" ({v:.2}x RT)");
        }
        put!(
            "\nBottleneck:  {} | health={} | dropped={}",
            p.bottleneck,
            p.health_status,
            p.frames_dropped
        );
        if p.realtime_deadline {
            put!(" | deadline_misses={}", p.deadline_misses);
        }
        if p.pipeline_delay_frames > 0 {
            put!(
                " | delay={:.1} ms ({}f)",
                p.pipeline_delay_ms,
                p.pipeline_delay_frames
            );
        }
        let st = &p.stages;
        let mut parts = vec![format_stage("src", &st.source_wait)];
        for (lbl, stat, always) in [
            ("up", &st.upload, false),
            ("trk", &st.tracking, false),
            ("stitch", &st.stitch, true),
            ("rb", &st.readback, true),
            ("nsync", &st.native_sync, false),
            ("wait", &st.sink_wait, false),
            ("other", &st.unattributed, false),
        ] {
            if lbl == "trk" && st.detection_per_invocation.samples > 0 {
                let d = &st.detection_per_invocation;
                parts.push(format!(
                    "det={:.1}/f ({:.1}/run, p95 {:.1})",
                    st.detection_amortized_ms, d.mean_ms, d.p95_ms
                ));
            }
            if lbl == "wait" {
                if st.replay.samples > 0 {
                    parts.push(format_stage("replay", &st.replay));
                }
                parts.push(format!("sub={:.1}", st.submit.mean_ms));
            }
            if lbl == "other" && st.pacing_wait.mean_ms > 0.005 {
                parts.push(format!("pace={:.1}", st.pacing_wait.mean_ms));
            }
            if always || stat.mean_ms > 0.005 || stat.p95_ms > 0.05 {
                parts.push(format_stage(lbl, stat));
            }
        }
        let t = &st.total;
        let (tm, t50, t95, t99) = (t.mean_ms, t.p50_ms, t.p95_ms, t.p99_ms);
        put!(
            "\nStages (ms): {} | total={tm:.1} (p50 {t50:.1}, p95 {t95:.1}, p99 {t99:.1})\n",
            parts.join(" | ")
        );
        if p.encode_worker.is_some() || p.backpressure_stalls > 0 || p.pacing_wait_ms > 0.0 {
            if let Some(w) = &p.encode_worker {
                let (m, p50, p95, p99) = (w.mean_ms, w.p50_ms, w.p95_ms, w.p99_ms);
                put!(
                    "Worker (ms): mean={m:.1} (p50 {p50:.1}, p95 {p95:.1}, p99 {p99:.1}) | backpressure: "
                );
            } else {
                put!("Backpressure: ");
            }
            put!(
                "{} stalls / {:.1} ms",
                p.backpressure_stalls,
                p.backpressure_ms
            );
            if p.pacing_wait_ms > 0.0 {
                put!(" | pacing: {:.1} ms", p.pacing_wait_ms);
            }
            s.push('\n');
        }
        if let Some(u) = &p.upstream
            && u.frames_decoded > 0
        {
            put!(
                "Upstream:    {} frames | decode={:.1} ms/f",
                u.frames_decoded,
                u.mean_decode_ms()
            );
            if u.hw_transfer_ms > 0.0 {
                put!(" | transfer={:.1} ms/f", u.mean_hw_transfer_ms());
            }
            if u.convert_ms > 0.0 {
                put!(" | convert={:.1} ms/f", u.mean_convert_ms());
            }
            s.push('\n');
        }
        s
    }
}

fn non_empty(s: &str) -> Option<&str> {
    let t = s.trim();
    (!t.is_empty()).then_some(t)
}

fn format_stage(label: &str, s: &StageTimingStats) -> String {
    if s.p95_ms >= 0.05 {
        format!("{label}={:.1} (p95 {:.1})", s.mean_ms, s.p95_ms)
    } else {
        format!("{label}={:.1}", s.mean_ms)
    }
}

fn format_resolutions(cams: usize, res: &[(u32, u32)]) -> String {
    match res {
        [] => format!("{cams} cam"),
        [first, rest @ ..] if rest.iter().all(|r| r == first) => {
            format!("{}x {}x{}", res.len(), first.0, first.1)
        }
        _ => {
            let list: Vec<_> = res.iter().map(|(w, h)| format!("{w}x{h}")).collect();
            format!("{cams} cams ({})", list.join(" + "))
        }
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn format_input_color_space(yuv: YuvColor, is_hdr: bool) -> String {
    let m = match yuv.matrix {
        YuvMatrix::Bt709 => "BT.709",
        YuvMatrix::Bt2020Ncl => "BT.2020",
        YuvMatrix::Bt601 => "BT.601",
    };
    match yuv.transfer {
        ColorTransfer::Pq => format!("HDR10 (PQ / {m})"),
        ColorTransfer::Hlg => format!("HLG ({m})"),
        ColorTransfer::Sdr if is_hdr => format!("HDR ({m})"),
        ColorTransfer::Sdr => format!("SDR ({m})"),
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn format_output_color_mode(
    src_yuv: YuvColor,
    src_hdr: bool,
    mode: OutputColorMode,
) -> String {
    if !src_hdr {
        return format_input_color_space(
            YuvColor {
                transfer: ColorTransfer::Sdr,
                ..src_yuv
            },
            false,
        );
    }
    match mode {
        OutputColorMode::ToneMapSdr(ToneMapOperator::Bt2390) => "HDR->SDR (BT.2390)".into(),
        OutputColorMode::ToneMapSdr(ToneMapOperator::ReinhardExtended) => {
            "HDR->SDR (Reinhard)".into()
        }
        OutputColorMode::Passthrough => match src_yuv.transfer {
            ColorTransfer::Pq => "HDR10 passthrough".into(),
            ColorTransfer::Hlg => "HLG passthrough".into(),
            ColorTransfer::Sdr => "HDR passthrough".into(),
        },
    }
}

#[cfg_attr(not(any(feature = "ffmpeg", test)), allow(dead_code))]
fn collect_host_system(
    gpu_name: &str,
    gpu_backend: Option<&str>,
    gpu_driver: Option<&str>,
) -> BenchmarkSystem {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory_specifics(sysinfo::MemoryRefreshKind::nothing().with_ram());
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());
    let mem = sys.total_memory();
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or_else(|_| sys.cpus().len());
    BenchmarkSystem {
        reco_version: option_env!("GIT_HASH")
            .filter(|h| !h.is_empty())
            .map_or_else(
                || env!("CARGO_PKG_VERSION").into(),
                |h| format!("{} ({h})", env!("CARGO_PKG_VERSION")),
            ),
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        cpu_model: sys
            .cpus()
            .first()
            .and_then(|c| non_empty(c.brand()))
            .map(Into::into),
        cpu_logical_cores: cores,
        ram_gib: (mem > 0)
            .then(|| ((mem as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() / 10.0),
        gpu_name: non_empty(gpu_name).unwrap_or("unknown").into(),
        gpu_backend: gpu_backend.and_then(non_empty).map(Into::into),
        gpu_driver: gpu_driver.and_then(non_empty).map(Into::into),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::telemetry::TelemetryCollector;

    #[test]
    fn benchmark_report_formats_clocks_and_redacts_model_paths() {
        let secret = "/home/secretuser/club/custom_club_ball.onnx";
        let mut r = TelemetryCollector::new().export_report();
        (
            r.frames_acquired,
            r.frames_rendered,
            r.detection_invocations,
        ) = (900, 900, 300);
        r.stages.detection_per_invocation = StageTimingStats {
            samples: 300,
            mean_ms: 4.5,
            p50_ms: 4.4,
            p95_ms: 5.2,
            p99_ms: 5.8,
            max_ms: 7.0,
        };
        r.stages.detection_amortized_ms = 1.5;
        r.gpu_name = "Test GPU".into();
        r.detector_name = Some("ort".into());
        r.execution_provider = Some("TensorRT".into());
        r.model_class = Some(secret.into());

        let clocks = JobClocks {
            setup: Duration::from_millis(600),
            run: Duration::from_secs(4),
            finalize: Duration::from_millis(250),
            wall: Duration::from_millis(4850),
        };
        let inp = BenchmarkInput {
            camera_count: 2,
            resolutions: vec![(3840, 2160); 2],
            fps: 30.0,
            bit_depth: Some(8),
            bit_depths: None,
            decode_mode: "GPU zero-copy".into(),
            color_space: "SDR (BT.709)".into(),
        };
        let out = BenchmarkOutput {
            width: 1920,
            height: 1080,
            codec: "HEVC".into(),
            encoder: "hevc_nvenc".into(),
            preset: Some("p4".into()),
            quality: "balanced".into(),
            bit_depth: 8,
            color_mode: "SDR (BT.709)".into(),
            container: "mp4".into(),
            file_size_mib: None,
            mb_per_min: None,
            completion: RunCompletion::Completed,
        };
        let b = ExportBenchmarkReport::from_export_report(
            &r,
            clocks,
            inp,
            out,
            Some("Vulkan"),
            Some("560.35"),
            Some(150 * 1024 * 1024),
            1.5,
        );
        assert_eq!(b.ai.as_ref().unwrap().model_class, "custom");
        assert_eq!(b.performance.wall_ms, 4850.0);
        let (text, json) = (b.to_shareable_text(), serde_json::to_string(&b).unwrap());
        assert!(
            [secret, "secretuser", "custom_club_ball"]
                .iter()
                .all(|s| !text.contains(s) && !json.contains(s))
        );
        assert!(text.contains("2x 3840x2160 @ 30.00 fps"));
        assert!(text.contains("det=1.5/f (4.5/run, p95 5.2)"));
        assert!(text.contains("225.0 export fps (7.50x RT)"));
        assert!(!text.contains("replay=") && !text.contains("Upstream:"));
        assert!(!json.contains("\"upstream\""));
    }

    #[test]
    fn benchmark_report_formats_and_serializes_replay_and_upstream() {
        let mut r = TelemetryCollector::new().export_report();
        (r.frames_acquired, r.frames_rendered) = (100, 100);
        r.gpu_name = "Test GPU".into();
        r.stages.replay = StageTimingStats {
            samples: 100,
            mean_ms: 2.4,
            p50_ms: 2.3,
            p95_ms: 3.1,
            p99_ms: 3.5,
            max_ms: 4.0,
        };
        r.upstream = Some(UpstreamDecodeStats {
            frames_decoded: 200,
            decode_ms: 240.0,
            hw_transfer_ms: 0.0,
            convert_ms: 0.0,
        });
        let clocks = JobClocks {
            setup: Duration::from_millis(100),
            run: Duration::from_secs(1),
            finalize: Duration::from_millis(50),
            wall: Duration::from_millis(1150),
        };
        let mk_input = || BenchmarkInput {
            camera_count: 2,
            resolutions: vec![(1920, 1080); 2],
            fps: 30.0,
            bit_depth: Some(8),
            bit_depths: None,
            decode_mode: "GPU zero-copy".into(),
            color_space: "SDR (BT.709)".into(),
        };
        let mk_output = || BenchmarkOutput {
            width: 1920,
            height: 1080,
            codec: "H.264".into(),
            encoder: "libx264".into(),
            preset: None,
            quality: "balanced".into(),
            bit_depth: 8,
            color_mode: "SDR (BT.709)".into(),
            container: "mp4".into(),
            file_size_mib: None,
            mb_per_min: None,
            completion: RunCompletion::Completed,
        };

        // Zero-copy: replay shown, upstream decode shown, zero transfer/convert omitted.
        let zc = ExportBenchmarkReport::from_export_report(
            &r,
            clocks,
            mk_input(),
            mk_output(),
            Some("Vulkan"),
            None,
            None,
            0.0,
        );
        let zc_text = zc.to_shareable_text();
        let zc_json = serde_json::to_string(&zc).unwrap();
        assert!(zc_text.contains("replay=2.4 (p95 3.1)"), "{zc_text}");
        assert!(
            zc_text.contains("Upstream:    200 frames | decode=1.2 ms/f"),
            "{zc_text}"
        );
        assert!(
            !zc_text.contains("transfer=") && !zc_text.contains("convert="),
            "{zc_text}"
        );
        assert!(zc_json.contains("\"replay\"") && zc_json.contains("\"upstream\""));

        // Host fallback: nonzero transfer and convert fields are formatted.
        r.upstream = Some(UpstreamDecodeStats {
            frames_decoded: 200,
            decode_ms: 200.0,
            hw_transfer_ms: 160.0,
            convert_ms: 80.0,
        });
        let host = ExportBenchmarkReport::from_export_report(
            &r,
            clocks,
            mk_input(),
            mk_output(),
            Some("Vulkan"),
            None,
            None,
            0.0,
        );
        let host_text = host.to_shareable_text();
        assert!(
            host_text.contains(
                "Upstream:    200 frames | decode=1.0 ms/f | transfer=0.8 ms/f | convert=0.4 ms/f"
            ),
            "{host_text}"
        );
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn end_to_end_stitch_job_emits_privacy_safe_benchmark() {
        use reco_core::calibration::{Calibration, Framing, Lens};
        use reco_core::source::{
            FrameSet, FrameSource, SourceError, SourceFrame, SourceInfo, StreamLayout, Yuv420pData,
        };
        use std::sync::{Arc, atomic::AtomicBool};

        struct Src(u64);
        impl FrameSource for Src {
            fn info(&self) -> SourceInfo {
                SourceInfo {
                    layout: StreamLayout::separate(vec![(64, 36)]),
                    fps: 30.0,
                    fps_rational: Some((30, 1)),
                    total_frames: Some(6),
                }
            }
            fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
                if self.0 >= 6 {
                    return Ok(None);
                }
                let pts = (self.0 as i64) * 33_333;
                self.0 += 1;
                let yuv = Yuv420pData {
                    size: (64, 36),
                    y: vec![120; 64 * 36],
                    u: vec![128; 32 * 18],
                    v: vec![128; 32 * 18],
                };
                Ok(Some(SourceFrame {
                    images: FrameSet::Yuv420p(vec![Arc::new(yuv)]),
                    pts_us: Some(pts),
                    capture: None,
                }))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("FC_SecretClub_2026_vs_Rivals.mp4");
        let cal = Calibration::new(
            vec![Lens::flat(64, 36)],
            reco_core::projection::Cylinder::default(),
            Framing::default(),
        );
        let cfg = crate::StitchConfig {
            cpu_stitch: true,
            geometry: crate::OutputGeometry::Fixed {
                width: 64,
                height: 36,
                fixed_pose: None,
            },
            metadata_comment: Some("club=FC_SecretClub_2026 secret-stream-key".into()),
            ..Default::default()
        };
        let hooks = crate::StitchHooks {
            on_session: Some(Box::new(|s, _| {
                s.telemetry_mut()
                    .set_detector("ort".into(), "CPU (fallback)".into());
                s.telemetry_mut()
                    .set_model_class(classify_model_family(Path::new(
                        "/home/secretuser/custom_ball.onnx",
                    )));
                Ok(())
            })),
            ..Default::default()
        };
        let res = crate::run_stitch_job(
            crate::StitchInput::supplied(Src(0)),
            cal.into(),
            &out,
            cfg,
            hooks,
            &Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        assert!(
            res.frames_processed == 6
                && res.run_elapsed > Duration::ZERO
                && res.first_output_elapsed.is_some()
        );
        assert!(res.elapsed >= res.startup_elapsed + res.run_elapsed);
        let b = res.benchmark.as_ref().unwrap();
        assert!(
            b.ai.as_ref().unwrap().model_class == "custom"
                && b.output.file_size_mib.is_some_and(|m| m > 0.0)
        );
        let (text, json) = (b.to_shareable_text(), serde_json::to_string(b).unwrap());
        let d = dir.path().to_string_lossy();
        let leaks = [
            "FC_SecretClub",
            "Rivals",
            "secretuser",
            "custom_ball",
            "secret-stream-key",
            d.as_ref(),
        ];
        assert!(leaks.iter().all(|s| !text.contains(s) && !json.contains(s)));
    }
}
