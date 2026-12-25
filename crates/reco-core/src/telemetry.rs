//! Always-on rolling telemetry and full-session cumulative export reports for the stitch pipeline.

use std::fmt;
use std::path::Path;
use std::time::{Duration, Instant};

pub use crate::lookahead::LookaheadMode;

pub(crate) const TELEMETRY_WINDOW: usize = 256;

/// Schema version for [`ExportReport`].
pub const EXPORT_REPORT_SCHEMA_VERSION: u32 = 1;

const HIST_SUB_BITS: u32 = 5;
const HIST_SUB_COUNT: usize = 1 << HIST_SUB_BITS;
const HIST_MIN_EXP: u32 = 10; // ~1 us
const HIST_MAX_EXP: u32 = 36; // ~68.7 s (<= 1.6% midpoint error)
const HIST_OVERFLOW_BUCKET: usize =
    HIST_SUB_COUNT + (HIST_MAX_EXP - HIST_MIN_EXP) as usize * HIST_SUB_COUNT;
const HIST_NUM_BUCKETS: usize = HIST_OVERFLOW_BUCKET + 1;

/// Full-session cumulative timing accumulator using exact nanosecond sums,
/// exact min/max, and a bounded log-linear histogram for full-run quantiles.
#[derive(Clone)]
pub(crate) struct StageAccumulator {
    count: u64,
    sum_ns: u128,
    min_ns: u64,
    max_ns: u64,
    buckets: Box<[u64; HIST_NUM_BUCKETS]>,
}

impl Default for StageAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl StageAccumulator {
    pub(crate) fn new() -> Self {
        Self {
            count: 0,
            sum_ns: 0,
            min_ns: u64::MAX,
            max_ns: 0,
            buckets: Box::new([0; HIST_NUM_BUCKETS]),
        }
    }

    pub(crate) fn push(&mut self, duration: Duration) {
        let ns = duration.as_nanos().min(u64::MAX as u128) as u64;
        self.count += 1;
        self.sum_ns += u128::from(ns);
        self.min_ns = self.min_ns.min(ns);
        self.max_ns = self.max_ns.max(ns);
        self.buckets[Self::bucket_index(ns)] += 1;
    }

    fn bucket_index(ns: u64) -> usize {
        if ns < (1u64 << HIST_MIN_EXP) {
            (ns >> (HIST_MIN_EXP - HIST_SUB_BITS)) as usize
        } else if ns >= (1u64 << HIST_MAX_EXP) {
            HIST_OVERFLOW_BUCKET
        } else {
            let msb = 63 - ns.leading_zeros();
            let shift = msb - HIST_SUB_BITS;
            let sub = ((ns >> shift) & (HIST_SUB_COUNT as u64 - 1)) as usize;
            HIST_SUB_COUNT + (msb - HIST_MIN_EXP) as usize * HIST_SUB_COUNT + sub
        }
    }

    fn bucket_midpoint_ns(idx: usize) -> u64 {
        if idx < HIST_SUB_COUNT {
            let width = 1u64 << (HIST_MIN_EXP - HIST_SUB_BITS);
            (idx as u64) * width + (width >> 1)
        } else if idx >= HIST_OVERFLOW_BUCKET {
            1u64 << HIST_MAX_EXP
        } else {
            let rel = idx - HIST_SUB_COUNT;
            let shift = (HIST_MIN_EXP + (rel / HIST_SUB_COUNT) as u32) - HIST_SUB_BITS;
            let lower = ((HIST_SUB_COUNT + rel % HIST_SUB_COUNT) as u64) << shift;
            lower + (1u64 << (shift - 1))
        }
    }

    fn quantile_ms(&self, q: f64) -> f64 {
        let rank = ((self.count as f64 * q.clamp(0.0, 1.0)).ceil() as u64).clamp(1, self.count);
        let mut seen = 0u64;
        for (idx, &count) in self.buckets.iter().enumerate() {
            seen += count;
            if count > 0 && seen >= rank {
                return Self::bucket_midpoint_ns(idx).clamp(self.min_ns, self.max_ns) as f64 / 1e6;
            }
        }
        self.max_ns as f64 / 1e6
    }

    pub(crate) fn to_stats(&self) -> StageTimingStats {
        if self.count == 0 {
            return StageTimingStats::default();
        }
        StageTimingStats {
            samples: self.count,
            mean_ms: self.sum_ns as f64 / self.count as f64 / 1e6,
            p50_ms: self.quantile_ms(0.50),
            p95_ms: self.quantile_ms(0.95),
            p99_ms: self.quantile_ms(0.99),
            max_ms: self.max_ns as f64 / 1e6,
        }
    }
}

/// Full-run summary statistics for one pipeline stage or worker resource.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct StageTimingStats {
    /// Number of recorded samples across the full session.
    pub samples: u64,
    /// Exact arithmetic mean across all samples (ms).
    pub mean_ms: f64,
    /// Full-session 50th percentile (median) duration (ms).
    pub p50_ms: f64,
    /// Full-session 95th percentile duration (ms).
    pub p95_ms: f64,
    /// Full-session 99th percentile duration (ms).
    pub p99_ms: f64,
    /// Exact maximum sample observed across the full session (ms).
    pub max_ms: f64,
}

/// GPU hardware timestamp query coverage counters for a single pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct GpuPassTimestampCoverage {
    /// Total pass executions where timestamp capture was attempted.
    pub attempted: u64,
    /// Completed timestamp pairs successfully read back.
    pub collected: u64,
    /// Attempts skipped (ring saturated, abandoned, invalid, or device lost).
    pub skipped: u64,
}

/// GPU hardware pass timestamp coverage collected under the `profiling` feature.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct GpuTimestampReport {
    /// Main panoramic stitch render pass timestamp coverage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stitch: Option<GpuPassTimestampCoverage>,
    /// Render-target to NV12/P010 compute conversion pass timestamp coverage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yuv_convert: Option<GpuPassTimestampCoverage>,
}

/// Privacy-safe cumulative upstream decode, hardware transfer, and host conversion counters.
///
/// Counters aggregate work across all individual camera frames decoded by the source (e.g. a
/// 2-camera stereo source decoding 100 synchronized pairs reports `frames_decoded == 200` and
/// cumulative wall time summed across all camera decoder threads).
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct UpstreamDecodeStats {
    /// Total individual camera frames decoded across all camera streams.
    pub frames_decoded: u64,
    /// Cumulative codec demux/decode time summed across camera decoder threads (ms).
    pub decode_ms: f64,
    /// Cumulative GPU-to-CPU hardware frame transfer time (`av_hwframe_transfer_data`, ms).
    pub hw_transfer_ms: f64,
    /// Cumulative host pixel conversion time (`swscale` and host plane packing, ms).
    pub convert_ms: f64,
}

impl UpstreamDecodeStats {
    /// Mean codec decode time per decoded camera frame (ms), or `0.0` when `frames_decoded == 0`.
    pub fn mean_decode_ms(&self) -> f64 {
        if self.frames_decoded > 0 {
            self.decode_ms / self.frames_decoded as f64
        } else {
            0.0
        }
    }

    /// Mean GPU-to-CPU hardware transfer time per decoded camera frame (ms), or `0.0` when `frames_decoded == 0`.
    pub fn mean_hw_transfer_ms(&self) -> f64 {
        if self.frames_decoded > 0 {
            self.hw_transfer_ms / self.frames_decoded as f64
        } else {
            0.0
        }
    }

    /// Mean host pixel conversion time per decoded camera frame (ms), or `0.0` when `frames_decoded == 0`.
    pub fn mean_convert_ms(&self) -> f64 {
        if self.frames_decoded > 0 {
            self.convert_ms / self.frames_decoded as f64
        } else {
            0.0
        }
    }

    /// Whether all counters are zero.
    pub fn is_empty(&self) -> bool {
        self.frames_decoded == 0
            && self.decode_ms == 0.0
            && self.hw_transfer_ms == 0.0
            && self.convert_ms == 0.0
    }

    /// Return the non-negative delta from an `earlier` cumulative snapshot of the same source.
    pub fn saturating_sub(self, earlier: Self) -> Self {
        let sub_ms = |now: f64, prev: f64| {
            let delta = now - prev;
            if delta.is_finite() && delta > 0.0 {
                delta
            } else {
                0.0
            }
        };
        Self {
            frames_decoded: self.frames_decoded.saturating_sub(earlier.frames_decoded),
            decode_ms: sub_ms(self.decode_ms, earlier.decode_ms),
            hw_transfer_ms: sub_ms(self.hw_transfer_ms, earlier.hw_transfer_ms),
            convert_ms: sub_ms(self.convert_ms, earlier.convert_ms),
        }
    }

    /// Add `delta` counters into this cumulative total.
    pub fn accumulate(&mut self, delta: Self) {
        self.frames_decoded = self.frames_decoded.saturating_add(delta.frames_decoded);
        if delta.decode_ms.is_finite() && delta.decode_ms > 0.0 {
            self.decode_ms += delta.decode_ms;
        }
        if delta.hw_transfer_ms.is_finite() && delta.hw_transfer_ms > 0.0 {
            self.hw_transfer_ms += delta.hw_transfer_ms;
        }
        if delta.convert_ms.is_finite() && delta.convert_ms > 0.0 {
            self.convert_ms += delta.convert_ms;
        }
    }
}

/// Map a model file or directory path to an allowlisted standard model family label,
/// or `"custom"` for any unrecognized name.
pub fn classify_model_family(path: &Path) -> &'static str {
    const MODELS: &[&str] = &[
        "yolo26x", "yolo26l", "yolo26m", "yolo26s", "yolo26n", "yolo12x", "yolo12l", "yolo12m",
        "yolo12s", "yolo12n", "yolo11x", "yolo11l", "yolo11m", "yolo11s", "yolo11n", "yolov10x",
        "yolov10l", "yolov10b", "yolov10m", "yolov10s", "yolov10n", "yolov9e", "yolov9c",
        "yolov9m", "yolov9s", "yolov9t", "yolov8x", "yolov8l", "yolov8m", "yolov8s", "yolov8n",
        "yolov7", "yolov5x", "yolov5l", "yolov5m", "yolov5s", "yolov5n", "rtdetr", "rf-detr",
    ];
    let Some(raw) = path.to_str() else {
        return "custom";
    };
    let leaf = raw
        .rsplit(['/', '\\'])
        .find(|s| !s.is_empty())
        .unwrap_or("");
    let stem = leaf.rsplit_once('.').map_or(leaf, |(s, _)| s);
    if stem.is_empty() {
        return "custom";
    }
    let lower = stem.to_ascii_lowercase();
    for token in lower.split(['_', '-', '.', ' ']) {
        let normalized = token
            .strip_prefix("yolov11")
            .map(|sfx| format!("yolo11{sfx}"));
        let key = normalized.as_deref().unwrap_or(token);
        if let Some(&canonical) = MODELS.iter().find(|&&m| m == key) {
            return canonical;
        }
    }
    if lower.contains("rf-detr") || lower.contains("rf_detr") {
        return "rf-detr";
    }
    "custom"
}

/// Fixed-size rolling window of nanosecond durations.
pub(crate) struct DurationRing<const N: usize> {
    buf: [u64; N],
    head: usize,
    len: usize,
    sum_ns: u128,
}

impl<const N: usize> DurationRing<N> {
    pub(crate) fn new() -> Self {
        Self {
            buf: [0; N],
            head: 0,
            len: 0,
            sum_ns: 0,
        }
    }

    pub(crate) fn push(&mut self, duration: Duration) {
        let ns = duration.as_nanos().min(u64::MAX as u128) as u64;
        if self.len == N {
            self.sum_ns -= u128::from(self.buf[self.head]);
        } else {
            self.len += 1;
        }
        self.buf[self.head] = ns;
        self.sum_ns += u128::from(ns);
        self.head = (self.head + 1) % N;
    }

    pub(crate) fn clear(&mut self) {
        self.buf = [0; N];
        self.head = 0;
        self.len = 0;
        self.sum_ns = 0;
    }

    pub(crate) fn avg_ms(&self) -> f32 {
        if self.len == 0 {
            0.0
        } else {
            (self.sum_ns as f64 / self.len as f64 / 1e6) as f32
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FrameTiming {
    pub(crate) source_wait: Duration,
    pub(crate) upload: Duration,
    pub(crate) detection: Duration,
    pub(crate) detection_ran: bool,
    pub(crate) tracking: Duration,
    pub(crate) stitch: Duration,
    pub(crate) readback: Duration,
    pub(crate) native_sync: Duration,
    pub(crate) replay: Duration,
    pub(crate) submit: Duration,
    pub(crate) sink_wait: Duration,
    pub(crate) pacing_wait: Duration,
    pub(crate) total: Duration,
    /// `true` when this frame produced a completed output handoff (false while GPU delivery ring is priming).
    pub(crate) output_delivered: bool,
    /// `true` when the executor was not invoked (e.g. sole sink detached during buffer acquisition).
    pub(crate) skipped_render: bool,
}

impl FrameTiming {
    pub(crate) fn unattributed(self) -> Duration {
        let named = self
            .source_wait
            .saturating_add(self.upload)
            .saturating_add(self.detection)
            .saturating_add(self.tracking)
            .saturating_add(self.stitch)
            .saturating_add(self.readback)
            .saturating_add(self.native_sync)
            .saturating_add(self.replay)
            .saturating_add(self.submit)
            .saturating_add(self.sink_wait)
            .saturating_add(self.pacing_wait);
        self.total.saturating_sub(named)
    }
}

macro_rules! display_enum {
    ($ty:ty { $($v:ident => $s:literal),+ $(,)? }) => {
        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(match self { $(Self::$v => $s),+ })
            }
        }
    };
}

/// Primary throughput limiter in the recent rolling window or finalized export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineBottleneck {
    /// Insufficient timing data.
    Unknown,
    /// Waiting on `FrameSource::next_frame` (decode or upstream starvation).
    Source,
    /// Output sink worker backpressure or encoder saturation.
    Sink,
    /// Active detection dispatch.
    Detection,
    /// Tracking, panning, and coverage resolution.
    Tracking,
    /// Native staging or host upload.
    Upload,
    /// Render command encoding or software stitching.
    Stitch,
    /// GPU conversion/readback or CPU NV12 conversion.
    Readback,
    /// Interop completion wait (`NativeReadGuard::finish`).
    NativeSync,
    /// Stacked replay packing or encoding.
    Replay,
    /// Active synchronous sink delivery work.
    Submit,
    /// Healthy live or real-time paced pipeline limited by media clock / arrival cadence.
    Paced,
    /// No single stage dominates.
    Balanced,
}

display_enum!(PipelineBottleneck {
    Unknown => "unknown", Source => "source", Sink => "sink", Detection => "detection",
    Tracking => "tracking", Upload => "upload", Stitch => "stitch", Readback => "readback",
    NativeSync => "native_sync", Replay => "replay", Submit => "submit", Paced => "paced",
    Balanced => "balanced",
});

/// Delivery mode of an attached output sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SinkDeliveryKind {
    /// Dedicated worker thread behind a bounded queue.
    Threaded,
    /// Synchronous delivery on the pipeline thread.
    Inline,
}

/// Error policy of an attached output sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SinkPolicyKind {
    /// Failure aborts the session.
    Abort,
    /// Failure detaches only this sink while others continue.
    Detach,
}

/// Operational health of an individual output sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SinkHealth {
    /// Active without drops or failures.
    Healthy,
    /// Active with frame drops.
    Degraded,
    /// Finalized cleanly.
    Finished,
    /// Optional sink failed and was detached.
    Detached,
    /// Critical sink failed.
    Failed,
}

display_enum!(SinkHealth {
    Healthy => "healthy", Degraded => "degraded", Finished => "finished",
    Detached => "detached", Failed => "failed",
});

/// Per-sink telemetry and health snapshot.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SinkTelemetry {
    /// Human-readable sink name.
    pub name: String,
    /// Threaded vs inline delivery mode.
    pub delivery: SinkDeliveryKind,
    /// Abort vs Detach error policy.
    pub error_policy: SinkPolicyKind,
    /// Current sink health status.
    pub health: SinkHealth,
    /// Frames submitted to this sink.
    pub frames_submitted: u64,
    /// Frames consumed by this sink.
    pub frames_consumed: u64,
    /// Cumulative frames dropped internally or abandoned on failure.
    pub frames_dropped: u64,
    /// Frames currently queued waiting for the worker (excludes the frame actively
    /// being consumed; `0` for inline/finished sinks, never exceeds `queue_capacity`).
    pub queue_depth: usize,
    /// Bounded channel capacity (`0` for inline sinks).
    pub queue_capacity: usize,
    /// Recent-window mean `OutputSink::consume` duration (ms).
    pub avg_consume_ms: f32,
    /// Times `submit` blocked on a full bounded queue.
    pub backpressure_stalls: u64,
    /// Cumulative time `submit` spent blocked on backpressure (ms).
    pub backpressure_ms: f32,
    /// Whether this sink stalled within the rolling telemetry window.
    pub backpressure_recent: bool,
    /// Failure message if failed or detached.
    pub last_error: Option<String>,
}

/// Overall session health classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionHealthStatus {
    /// All sinks healthy/finished, zero dropped frames, and within real-time frame
    /// deadlines when real-time enforcement is active.
    Healthy,
    /// At least one sink degraded, dropped frames, or detached, or a real-time
    /// session is missing its frame-period deadline.
    Degraded,
    /// A critical (`Abort`) sink failed.
    Failed,
}

display_enum!(SessionHealthStatus { Healthy => "healthy", Degraded => "degraded", Failed => "failed" });

/// Aggregated session health and recording isolation status.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SessionHealth {
    /// Overall session health status.
    pub status: SessionHealthStatus,
    /// `true` when no `Abort`-policy sink failed or dropped frames.
    pub recording_unaffected: bool,
    /// Total frames dropped across all sinks.
    pub sink_frames_dropped: u64,
    /// Cumulative frames that exceeded the nominal source frame-period budget.
    pub deadline_misses: u64,
}

#[derive(Clone, Copy, Default)]
struct FrameRecord {
    timing: FrameTiming,
    at: Option<Instant>,
    recorded_period: Option<Duration>,
    missed_deadline: bool,
}

/// Full-run per-stage timing breakdown over every processed frame in the session.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct ExportStageTimings {
    /// Time waiting in `FrameSource::next_frame`.
    pub source_wait: StageTimingStats,
    /// Native staging or host-to-GPU upload work.
    pub upload: StageTimingStats,
    /// Per-invocation detection latency (`samples == detection_invocations`).
    pub detection_per_invocation: StageTimingStats,
    /// Amortized detection time per processed frame (ms).
    pub detection_amortized_ms: f64,
    /// Tracking, panning, and coverage resolution.
    pub tracking: StageTimingStats,
    /// Render command encoding or CPU stitching.
    pub stitch: StageTimingStats,
    /// Pure GPU output conversion/readback or CPU NV12 conversion (excludes native interop sync).
    pub readback: StageTimingStats,
    /// Native GPU interop completion waits (`NativeReadGuard::finish`) across immediate and lookahead paths.
    pub native_sync: StageTimingStats,
    /// Stacked replay packing or encoding work (`samples == 0` when replay is inactive).
    pub replay: StageTimingStats,
    /// Synchronous sink submission/handoff work.
    pub submit: StageTimingStats,
    /// Unpaced blocking backpressure waits on full sink queues.
    pub sink_wait: StageTimingStats,
    /// Deliberate media-clock pacing waits.
    pub pacing_wait: StageTimingStats,
    /// Residual host-thread time not attributed to a named stage (`total - sum(named_stages)`).
    pub unattributed: StageTimingStats,
    /// Full pipeline-thread wall time per frame (including pacing waits).
    pub total: StageTimingStats,
    /// Effective pipeline-thread frame time (`total - pacing_wait`).
    pub effective_total: StageTimingStats,
}

/// Full-session cumulative metrics for a single output sink.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SinkExportReport {
    /// Human-readable sink name (internal diagnostic label; excluded from privacy-safe benchmark reports).
    pub name: String,
    /// Threaded vs inline delivery mode.
    pub delivery: SinkDeliveryKind,
    /// Abort vs Detach error policy.
    pub error_policy: SinkPolicyKind,
    /// Final or current sink health status.
    pub health: SinkHealth,
    /// Cumulative frames submitted to this sink.
    pub frames_submitted: u64,
    /// Cumulative frames consumed by this sink.
    pub frames_consumed: u64,
    /// Cumulative frames dropped internally or abandoned on failure.
    pub frames_dropped: u64,
    /// Bounded channel capacity (`0` for inline or rendezvous sinks).
    pub queue_capacity: usize,
    /// Maximum observed queued-waiting depth during the session (never exceeds `queue_capacity`).
    pub max_queue_depth: usize,
    /// Full-session `OutputSink::consume` duration statistics excluding intentional pacing sleep.
    pub consume: StageTimingStats,
    /// Count of genuine unpaced backpressure stalls.
    pub backpressure_stalls: u64,
    /// Cumulative genuine unpaced backpressure wait time (ms).
    pub backpressure_ms: f64,
    /// Cumulative intentional pacing wait time overlapped on this sink (ms).
    pub pacing_wait_ms: f64,
    /// Total blocking wait count on full queue (unpaced backpressure + pacing waits).
    pub raw_blocked_stalls: u64,
    /// Total raw blocking wait time on full queue (ms, preserving raw blocked duration).
    pub raw_blocked_ms: f64,
}

/// Versioned full-session cumulative telemetry and timing report.
///
/// Unlike [`TelemetrySnapshot`], which uses a 256-frame rolling ring for live health,
/// `ExportReport` accumulates exact counts, nanosecond sums, maxima, and full-run
/// log-linear histogram quantiles across the entire session.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ExportReport {
    /// Schema version (`EXPORT_REPORT_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Total frames acquired from the source (or directly rendered without a source).
    pub frames_acquired: u64,
    /// Total output frames rendered by the executor.
    pub frames_rendered: u64,
    /// Acquired frames buffered in lookahead that were discarded before rendering (e.g. frame limit / cancel).
    pub frames_discarded_lookahead: u64,
    /// Frames submitted to the primary sink (`0` if no sinks were attached).
    pub frames_submitted: u64,
    /// Frames consumed by the primary sink (`0` if no sinks were attached).
    pub frames_consumed: u64,
    /// Total frames dropped across all sinks.
    pub frames_dropped: u64,
    /// Number of processed frames on which the detector ran.
    pub detection_invocations: u64,
    /// Configured detection interval (`1` = every frame).
    pub detection_interval: u64,
    /// Sum of mapped detections across processed frames.
    pub total_detections: u64,
    /// Mean mapped detections per processed frame.
    pub detections_per_frame: f64,
    /// Percentage of processed frames with an active ball track.
    pub ball_presence_pct: f64,
    /// Active frame-processing loop wall time (ms).
    pub run_ms: f64,
    /// Finalization time (GPU delivery drain + sink finish + event flush) outside `run_ms` (ms).
    pub finalize_ms: f64,
    /// Time from run start to the first completed output frame (ms), if any frame rendered.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_output_ms: Option<f64>,
    /// Nominal source frame rate, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nominal_fps: Option<f64>,
    /// Active processing throughput (`frames_rendered / (run_ms / 1000.0)`).
    pub run_fps: f64,
    /// Active processing speed relative to real time (`run_fps / nominal_fps`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_realtime_multiplier: Option<f64>,
    /// Whether real-time frame-period deadline enforcement was active.
    pub realtime_deadline: bool,
    /// Fixed structural pipeline delay in frames (`lookahead + delivery_ring`).
    pub pipeline_delay_frames: u32,
    /// Fixed structural pipeline delay in milliseconds at the nominal source rate.
    pub pipeline_delay_ms: f64,
    /// Active lookahead execution strategy resolved for this session.
    pub lookahead_mode: crate::lookahead::LookaheadMode,
    /// Full-session per-stage timing breakdown.
    pub stages: ExportStageTimings,
    /// Full-session overlapped worker consume stats for the heaviest active threaded sink.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encode_worker: Option<StageTimingStats>,
    /// Total genuine unpaced backpressure stalls across all sinks.
    pub backpressure_stalls: u64,
    /// Cumulative genuine unpaced backpressure time across all sinks (ms).
    pub backpressure_ms: f64,
    /// Cumulative intentional pacing wait time across all sinks (ms).
    pub pacing_wait_ms: f64,
    /// Total raw blocking wait stalls across all sinks (backpressure + pacing).
    pub raw_blocked_stalls: u64,
    /// Total raw blocking wait duration across all sinks (ms).
    pub raw_blocked_ms: f64,
    /// Per-sink full-session cumulative telemetry.
    pub sinks: Vec<SinkExportReport>,
    /// Evidence-based full-session primary throughput limiter.
    pub bottleneck: PipelineBottleneck,
    /// Aggregated session health and recording isolation status.
    pub health: SessionHealth,
    /// Active GPU or software renderer label.
    pub gpu_name: String,
    /// Active encoder label, if configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_name: Option<String>,
    /// Active decode mode label, if configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_mode: Option<String>,
    /// Active detector backend name, if configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detector_name: Option<String>,
    /// Active AI inference execution provider, if configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_provider: Option<String>,
    /// Allowlisted model family label (e.g. `"yolo26s"` or `"custom"`), if detection was configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_class: Option<String>,
    /// Optional GPU pass timestamp coverage (populated under `profiling`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_timestamps: Option<GpuTimestampReport>,
    /// Optional cumulative upstream decode, transfer, and conversion counters from the source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upstream: Option<UpstreamDecodeStats>,
}

#[derive(Default)]
struct CumulativeStats {
    frames_acquired: u64,
    frames_rendered: u64,
    frames_discarded_lookahead: u64,
    detection_interval: u64,
    first_output_anchor: Option<Instant>,
    run_start: Option<Instant>,
    run_elapsed: Duration,
    finalize_elapsed: Duration,
    first_output_elapsed: Option<Duration>,
    realtime_deadline_misses: u64,
    cadence_ratio_sum: f64,
    cadence_samples: u64,
    single_source_stall: bool,
    /// Order: source_wait, upload, tracking, stitch, readback, native_sync, submit, sink_wait,
    /// pacing_wait, unattributed, total, effective_total.
    stages: [StageAccumulator; 12],
    replay: StageAccumulator,
    detection_invocations: StageAccumulator,
    detection_sum_ns: u128,
    retired_primary_submitted: u64,
    retired_primary_consumed: u64,
    retired_sink_reports: Vec<SinkExportReport>,
    retired_realtime_encode_over_budget: bool,
    model_class: Option<&'static str>,
    upstream: Option<UpstreamDecodeStats>,
}

impl CumulativeStats {
    fn new() -> Self {
        Self {
            detection_interval: 1,
            ..Default::default()
        }
    }
}

/// Always-on rolling telemetry and full-session cumulative export accumulator.
pub struct TelemetryCollector {
    frame_count: u64,
    ring: [FrameRecord; TELEMETRY_WINDOW],
    ring_head: usize,
    ring_len: usize,
    window_epoch: u64,
    total_detections: u64,
    ball_present_frames: u64,
    active_tracks: u32,
    session_start: Option<Instant>,
    nominal_fps: Option<f64>,
    nominal_period: Option<Duration>,
    explicit_realtime_deadline: bool,
    source_live: bool,
    deadline_misses: u64,
    cleared_backpressure_stalls: u64,
    cleared_backpressure_ms: f64,
    cleared_sink_frames_dropped: u64,
    cleared_abort_failed: bool,
    cleared_abort_dropped: bool,
    gpu_name: String,
    encoder_name: Option<String>,
    decode_mode: Option<String>,
    detector_name: Option<String>,
    execution_provider: Option<String>,
    lookahead_mode: crate::lookahead::LookaheadMode,
    cumulative: Box<CumulativeStats>,
}

impl Default for TelemetryCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryCollector {
    /// Create an empty telemetry collector.
    pub fn new() -> Self {
        Self {
            frame_count: 0,
            ring: [FrameRecord::default(); TELEMETRY_WINDOW],
            ring_head: 0,
            ring_len: 0,
            window_epoch: 0,
            total_detections: 0,
            ball_present_frames: 0,
            active_tracks: 0,
            session_start: None,
            nominal_fps: None,
            nominal_period: None,
            explicit_realtime_deadline: false,
            source_live: false,
            deadline_misses: 0,
            cleared_backpressure_stalls: 0,
            cleared_backpressure_ms: 0.0,
            cleared_sink_frames_dropped: 0,
            cleared_abort_failed: false,
            cleared_abort_dropped: false,
            gpu_name: String::new(),
            encoder_name: None,
            decode_mode: None,
            detector_name: None,
            execution_provider: None,
            lookahead_mode: crate::lookahead::LookaheadMode::Disabled,
            cumulative: Box::new(CumulativeStats::new()),
        }
    }

    /// Record the active GPU or software backend label.
    pub fn set_gpu_name(&mut self, name: String) {
        self.gpu_name = name;
    }

    /// Record the active encoder label.
    pub fn set_encoder_name(&mut self, name: String) {
        self.encoder_name = Some(name);
    }

    /// Record the active decode mode label.
    pub fn set_decode_mode(&mut self, mode: String) {
        self.decode_mode = Some(mode);
    }

    /// Record the active detector backend and inference execution provider.
    pub fn set_detector(&mut self, name: String, execution_provider: String) {
        self.detector_name = Some(name);
        self.execution_provider = Some(execution_provider);
    }

    /// Record the allowlisted model family label (from [`classify_model_family`]).
    pub fn set_model_class(&mut self, class: &'static str) {
        self.cumulative.model_class = Some(class);
    }

    /// Accumulate a per-run upstream decode, transfer, and conversion counter delta.
    ///
    /// Empty deltas are ignored so subsequent runs on sources without upstream counters
    /// preserve previously accumulated session totals.
    pub fn record_upstream_stats(&mut self, delta: UpstreamDecodeStats) {
        if delta.is_empty() {
            return;
        }
        self.cumulative
            .upstream
            .get_or_insert_default()
            .accumulate(delta);
    }

    /// Record the configured detection interval (`1` = every frame).
    pub(crate) fn set_detection_interval(&mut self, interval: u64) {
        self.cumulative.detection_interval = interval.max(1);
    }

    /// Record the active lookahead execution strategy for telemetry and export reports.
    pub(crate) fn set_lookahead_mode(&mut self, mode: crate::lookahead::LookaheadMode) {
        self.lookahead_mode = mode;
    }

    /// Set the nominal frame rate used for fixed pipeline delay and frame-period deadlines.
    ///
    /// Invalid or non-representable rates (`<= 0`, non-finite, or reciprocal period outside
    /// non-zero [`Duration`] range) clear any previously stored nominal rate. Changing the
    /// nominal period resets the rolling health/cadence window while preserving lifetime counters.
    pub fn set_nominal_fps(&mut self, fps: f64) {
        let new_period = period_from_fps(fps);
        let changed = new_period != self.nominal_period;
        match new_period {
            Some(period) => {
                self.nominal_fps = Some(fps);
                self.nominal_period = Some(period);
            }
            None => {
                self.nominal_fps = None;
                self.nominal_period = None;
            }
        }
        if changed {
            self.reset_rolling_window();
        }
    }

    /// Enable or disable explicit real-time frame-period deadline enforcement for
    /// streaming destinations (`true` for live RTMP/SRT egress; `false` for offline
    /// file exports unless the active source itself is live).
    ///
    /// Toggling effective deadline enforcement resets the rolling health/cadence window
    /// while preserving lifetime counters.
    pub fn set_realtime_deadline(&mut self, enabled: bool) {
        let before = self.effective_realtime_deadline();
        self.explicit_realtime_deadline = enabled;
        if self.effective_realtime_deadline() != before {
            self.reset_rolling_window();
        }
    }

    pub(crate) fn set_source_live(&mut self, live: bool) {
        let before = self.effective_realtime_deadline();
        self.source_live = live;
        if self.effective_realtime_deadline() != before {
            self.reset_rolling_window();
        }
    }

    pub(crate) fn window_epoch(&self) -> u64 {
        self.window_epoch
    }

    pub(crate) fn reset_rolling_window(&mut self) {
        self.ring = [FrameRecord::default(); TELEMETRY_WINDOW];
        self.ring_head = 0;
        self.ring_len = 0;
        self.window_epoch = self.window_epoch.wrapping_add(1);
    }

    pub(crate) fn retire_sink_wave(
        &mut self,
        retired: impl IntoIterator<Item = (SinkTelemetry, SinkExportReport, bool)>,
    ) {
        let mut wave = Vec::new();
        for (s, rep, over) in retired {
            self.cleared_backpressure_stalls = self
                .cleared_backpressure_stalls
                .saturating_add(s.backpressure_stalls);
            self.cleared_backpressure_ms += f64::from(s.backpressure_ms);
            self.cleared_sink_frames_dropped = self
                .cleared_sink_frames_dropped
                .saturating_add(s.frames_dropped);
            if s.error_policy == SinkPolicyKind::Abort {
                self.cleared_abort_failed |= s.health == SinkHealth::Failed;
                self.cleared_abort_dropped |= s.frames_dropped > 0;
            }
            self.cumulative.retired_realtime_encode_over_budget |= over;
            wave.push(rep);
        }
        if let Some(p) = select_primary_sink(&wave) {
            let c = &mut self.cumulative;
            c.retired_primary_submitted = c
                .retired_primary_submitted
                .saturating_add(p.frames_submitted);
            c.retired_primary_consumed =
                c.retired_primary_consumed.saturating_add(p.frames_consumed);
        }
        self.cumulative.retired_sink_reports.extend(wave);
    }

    fn effective_realtime_deadline(&self) -> bool {
        self.explicit_realtime_deadline || self.source_live
    }

    pub(crate) fn realtime_deadline_period_ms(&self) -> Option<f64> {
        self.effective_realtime_deadline()
            .then_some(self.nominal_period)
            .flatten()
            .map(|p| p.as_secs_f64() * 1000.0)
            .filter(|&ms| ms > 0.0)
    }

    pub(crate) fn start(&mut self) {
        self.session_start.get_or_insert_with(Instant::now);
    }

    pub(crate) fn anchor_manual_start(&mut self, start: Instant) {
        self.session_start.get_or_insert(start);
        self.cumulative.first_output_anchor.get_or_insert(start);
        self.cumulative.run_start.get_or_insert(start);
    }

    pub(crate) fn begin_run(&mut self, start: Instant) {
        self.session_start.get_or_insert(start);
        self.cumulative.first_output_anchor.get_or_insert(start);
        if let Some(prev) = self.cumulative.run_start.replace(start) {
            let dt = start.saturating_duration_since(prev);
            self.cumulative.run_elapsed = self.cumulative.run_elapsed.saturating_add(dt);
        }
    }

    pub(crate) fn finish_run(&mut self, elapsed: Duration) {
        self.cumulative.run_elapsed = self.cumulative.run_elapsed.saturating_add(elapsed);
        self.cumulative.run_start = None;
    }

    pub(crate) fn freeze_active_run(&mut self, at: Instant) {
        if let Some(rs) = self.cumulative.run_start.take() {
            let dt = at.saturating_duration_since(rs);
            self.cumulative.run_elapsed = self.cumulative.run_elapsed.saturating_add(dt);
        }
    }

    pub(crate) fn add_finalize_elapsed(&mut self, elapsed: Duration) {
        self.cumulative.finalize_elapsed = self.cumulative.finalize_elapsed.saturating_add(elapsed);
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn record_output_delivered(&mut self) {
        self.record_output_delivered_at(Instant::now());
    }

    fn record_output_delivered_at(&mut self, at: Instant) {
        let c = &mut self.cumulative;
        if c.first_output_elapsed.is_none()
            && let Some(a) = c.first_output_anchor.or(c.run_start).or(self.session_start)
        {
            c.first_output_elapsed = Some(at.saturating_duration_since(a));
        }
    }

    pub(crate) fn record_frame_acquired(&mut self) {
        self.cumulative.frames_acquired += 1;
    }

    pub(crate) fn record_lookahead_discarded(&mut self, count: u64) {
        let d = &mut self.cumulative.frames_discarded_lookahead;
        *d = d.saturating_add(count);
    }

    pub(crate) fn record_frame(&mut self, timing: FrameTiming) {
        self.record_frame_at(timing, Instant::now());
    }

    fn record_frame_at(&mut self, timing: FrameTiming, at: Instant) {
        let session_start = *self.session_start.get_or_insert(at);
        self.cumulative
            .first_output_anchor
            .get_or_insert(session_start);
        self.frame_count += 1;
        if !timing.skipped_render {
            self.cumulative.frames_rendered += 1;
        }
        if timing.output_delivered {
            self.record_output_delivered_at(at);
        }
        let frame_realtime = self.effective_realtime_deadline();
        let recorded_period = self.nominal_period;
        let missed_deadline =
            recorded_period.is_some_and(|period| frame_missed_deadline(timing, period));
        if missed_deadline {
            self.deadline_misses += 1;
            if frame_realtime {
                self.cumulative.realtime_deadline_misses += 1;
            }
        }

        // Update full-session cumulative accumulators (unaffected by rolling-window resets).
        let eff_total = effective_total(timing);
        let c = &mut self.cumulative;
        c.detection_sum_ns += timing.detection.as_nanos();
        if timing.detection_ran {
            c.detection_invocations.push(timing.detection);
        }
        if !timing.replay.is_zero() {
            c.replay.push(timing.replay);
        }
        let samples = [
            timing.source_wait,
            timing.upload,
            timing.tracking,
            timing.stitch,
            timing.readback,
            timing.native_sync,
            timing.submit,
            timing.sink_wait,
            timing.pacing_wait,
            timing.unattributed(),
            timing.total,
            eff_total,
        ];
        for (acc, dur) in c.stages.iter_mut().zip(samples) {
            acc.push(dur);
        }
        if frame_realtime && let Some(period) = recorded_period {
            if timing.source_wait > period.saturating_mul(2).saturating_add(period / 2) {
                c.single_source_stall = true;
            }
            c.cadence_ratio_sum += eff_total.as_secs_f64() / period.as_secs_f64();
            c.cadence_samples += 1;
        }

        // Update live rolling 256-frame ring.
        self.ring[self.ring_head] = FrameRecord {
            timing,
            at: Some(at),
            recorded_period,
            missed_deadline,
        };
        self.ring_head = (self.ring_head + 1) % TELEMETRY_WINDOW;
        self.ring_len = (self.ring_len + 1).min(TELEMETRY_WINDOW);
    }

    pub(crate) fn record_detections(&mut self, count: u32, active_tracks: u32, ball_present: bool) {
        self.total_detections += u64::from(count);
        self.active_tracks = active_tracks;
        self.ball_present_frames += u64::from(ball_present);
    }

    /// Build a standalone point-in-time live rolling snapshot (no sinks or pipeline delay).
    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.build_snapshot(Instant::now(), Vec::new(), 0)
    }

    /// Build a standalone full-session cumulative [`ExportReport`] (no sinks or pipeline delay).
    pub fn export_report(&self) -> ExportReport {
        self.build_export_report(Instant::now(), Vec::new(), Vec::new(), 0, None)
    }

    pub(crate) fn snapshot_for_session(
        &self,
        sinks: Vec<SinkTelemetry>,
        pipeline_delay_frames: u32,
    ) -> TelemetrySnapshot {
        self.build_snapshot(Instant::now(), sinks, pipeline_delay_frames)
    }

    pub(crate) fn export_report_for_session(
        &self,
        retired_sinks: Vec<(SinkExportReport, bool)>,
        active_sinks: Vec<SinkExportReport>,
        pipeline_delay_frames: u32,
        gpu_timestamps: Option<GpuTimestampReport>,
    ) -> ExportReport {
        self.build_export_report(
            Instant::now(),
            retired_sinks,
            active_sinks,
            pipeline_delay_frames,
            gpu_timestamps,
        )
    }

    fn build_snapshot(
        &self,
        now: Instant,
        sinks: Vec<SinkTelemetry>,
        pipeline_delay_frames: u32,
    ) -> TelemetrySnapshot {
        let elapsed = self
            .session_start
            .map_or(Duration::ZERO, |s| now.duration_since(s));
        let secs = elapsed.as_secs_f32();
        let fps_average = if secs > 0.0 {
            self.frame_count as f32 / secs
        } else {
            0.0
        };
        let start = if self.ring_len < TELEMETRY_WINDOW {
            0
        } else {
            self.ring_head
        };
        let last = (self.ring_head + TELEMETRY_WINDOW - 1) % TELEMETRY_WINDOW;
        let fps_recent = (self.ring_len >= 2)
            .then(|| self.ring[last].at.zip(self.ring[start].at))
            .flatten()
            .and_then(|(b, a)| {
                let dt = b.duration_since(a).as_secs_f32();
                (dt > 0.0).then(|| (self.ring_len - 1) as f32 / dt)
            })
            .unwrap_or(fps_average);

        let realtime_deadline = self.effective_realtime_deadline();
        let target_frame_period_ms = self
            .nominal_period
            .map_or(0.0, |p| (p.as_secs_f64() * 1000.0) as f32);
        let (mut sums, mut totals) = ([0.0_f64; 12], Vec::with_capacity(self.ring_len));
        let mut eff_total_sum_ms = 0.0_f64;
        let mut recent_deadline_misses = 0u32;
        let mut recent_bp_frames = 0u32;
        let mut cadence_ratio_sum = 0.0_f64;
        let mut cadence_samples = 0u32;
        let mut single_source_stall = false;
        for i in 0..self.ring_len {
            let rec = self.ring[(start + i) % TELEMETRY_WINDOW];
            let t = rec.timing;
            if rec.missed_deadline {
                recent_deadline_misses += 1;
            }
            if !t.sink_wait.is_zero() {
                recent_bp_frames += 1;
            }
            let eff_total = effective_total(t);
            eff_total_sum_ms += eff_total.as_secs_f64() * 1000.0;
            if let Some(period) = rec.recorded_period {
                if t.source_wait > period.saturating_mul(2).saturating_add(period / 2) {
                    single_source_stall = true;
                }
                cadence_ratio_sum += eff_total.as_secs_f64() / period.as_secs_f64();
                cadence_samples += 1;
            }
            let stages = [
                t.source_wait,
                t.upload,
                t.detection,
                t.tracking,
                t.stitch,
                t.readback,
                t.native_sync,
                t.replay,
                t.submit,
                t.sink_wait,
                t.pacing_wait,
                t.unattributed(),
            ];
            for (s, d) in sums.iter_mut().zip(stages) {
                *s += d.as_secs_f64() * 1000.0;
            }
            totals.push((t.total.as_secs_f64() * 1000.0) as f32);
        }
        let n = self.ring_len.max(1) as f64;
        let avgs = std::array::from_fn::<f64, 12, _>(|i| sums[i] / n);
        let avg_total_ms = totals.iter().sum::<f32>() / totals.len().max(1) as f32;
        let eff_avg_total_ms = eff_total_sum_ms / n;
        let deadline_miss_pct = if self.ring_len > 0 {
            recent_deadline_misses as f32 * 100.0 / self.ring_len as f32
        } else {
            0.0
        };
        totals.sort_by(f32::total_cmp);
        let p99_idx = ((totals.len() as f32 * 0.99) as usize).min(totals.len().saturating_sub(1));
        let p99_total_ms = totals.get(p99_idx).copied().unwrap_or(0.0);
        let pipeline_delay_ms = self
            .nominal_fps
            .filter(|_| pipeline_delay_frames > 0)
            .map_or(0.0, |fps| {
                (f64::from(pipeline_delay_frames) * 1000.0 / fps) as f32
            });

        let (mut active_enc, mut any_enc) = (0.0_f32, 0.0_f32);
        let mut has_recent_bp = false;
        let mut bp_ms_total = self.cleared_backpressure_ms;
        let mut bp_stalls = self.cleared_backpressure_stalls;
        let mut lifetime_dropped = self.cleared_sink_frames_dropped;
        let mut lifetime_abort_failed = self.cleared_abort_failed;
        let mut lifetime_abort_dropped = self.cleared_abort_dropped;
        let (mut current_dropped, mut current_abort_failed, mut any_issue) = (0u64, false, false);
        for s in &sinks {
            if s.delivery == SinkDeliveryKind::Threaded {
                any_enc = any_enc.max(s.avg_consume_ms);
                if !matches!(s.health, SinkHealth::Detached | SinkHealth::Failed) {
                    active_enc = active_enc.max(s.avg_consume_ms);
                    has_recent_bp |= s.backpressure_recent;
                }
            }
            bp_stalls = bp_stalls.saturating_add(s.backpressure_stalls);
            bp_ms_total += f64::from(s.backpressure_ms);
            current_dropped = current_dropped.saturating_add(s.frames_dropped);
            lifetime_dropped = lifetime_dropped.saturating_add(s.frames_dropped);
            if s.error_policy == SinkPolicyKind::Abort {
                let failed = s.health == SinkHealth::Failed;
                current_abort_failed |= failed;
                lifetime_abort_failed |= failed;
                lifetime_abort_dropped |= s.frames_dropped > 0;
            }
            any_issue |= !matches!(s.health, SinkHealth::Healthy | SinkHealth::Finished);
        }
        let bp_ms = bp_ms_total as f32;
        let encode_over_budget = realtime_deadline
            && self.ring_len > 0
            && target_frame_period_ms > 0.0
            && active_enc > target_frame_period_ms;
        let active_over_budget = realtime_deadline && recent_deadline_misses > 0;
        let sustained_cadence_loss =
            cadence_samples >= 4 && (cadence_ratio_sum / f64::from(cadence_samples)) > 1.15;
        let source_cadence_loss =
            realtime_deadline && (sustained_cadence_loss || single_source_stall);
        let realtime_over_budget = active_over_budget || encode_over_budget || source_cadence_loss;
        let status = classify_health(
            current_abort_failed,
            any_issue || current_dropped > 0 || realtime_over_budget,
        );
        let inv = if self.frame_count > 0 {
            1.0 / self.frame_count as f32
        } else {
            0.0
        };
        let recent_bp_ratio = if self.ring_len > 0 {
            f64::from(recent_bp_frames) / self.ring_len as f64
        } else {
            0.0
        };
        let has_recent_bp = has_recent_bp || recent_bp_frames > 0;
        let bottleneck = classify_bottleneck_evidence(&BottleneckInputs {
            frames: self.ring_len as u64,
            stage_ms: [
                avgs[0], avgs[1], avgs[2], avgs[3], avgs[4], avgs[5], avgs[6], avgs[7], avgs[8],
            ],
            detection_p95_invocation_ms: 0.0,
            avg_sink_wait_ms: avgs[9],
            avg_pacing_wait_ms: avgs[10],
            avg_total_ms: f64::from(avg_total_ms),
            avg_effective_total_ms: eff_avg_total_ms,
            encode_worker_ms: f64::from(active_enc),
            has_sink_backpressure: has_recent_bp,
            backpressure_stall_ratio: recent_bp_ratio,
            source_live: self.source_live,
            realtime_deadline,
            active_over_budget,
            encode_over_budget,
            source_cadence_loss,
        });
        TelemetrySnapshot {
            frames_processed: self.frame_count,
            elapsed,
            fps_average,
            fps_recent,
            realtime_deadline,
            target_frame_period_ms,
            deadline_miss_pct,
            pipeline_delay_frames,
            pipeline_delay_ms,
            lookahead_mode: self.lookahead_mode,
            bottleneck,
            avg_source_wait_ms: avgs[0] as f32,
            avg_upload_ms: avgs[1] as f32,
            avg_detection_ms: avgs[2] as f32,
            avg_tracking_ms: avgs[3] as f32,
            avg_stitch_ms: avgs[4] as f32,
            avg_readback_ms: avgs[5] as f32,
            avg_native_sync_ms: avgs[6] as f32,
            avg_replay_ms: avgs[7] as f32,
            avg_submit_ms: avgs[8] as f32,
            avg_sink_wait_ms: avgs[9] as f32,
            avg_pacing_wait_ms: avgs[10] as f32,
            avg_unattributed_ms: avgs[11] as f32,
            avg_total_ms,
            p99_total_ms,
            avg_encode_worker_ms: if active_enc > 0.0 {
                active_enc
            } else {
                any_enc
            },
            backpressure_stalls: bp_stalls,
            backpressure_ms: bp_ms,
            sinks,
            health: SessionHealth {
                status,
                recording_unaffected: !lifetime_abort_failed && !lifetime_abort_dropped,
                sink_frames_dropped: lifetime_dropped,
                deadline_misses: self.deadline_misses,
            },
            total_detections: self.total_detections,
            detections_per_frame: self.total_detections as f32 * inv,
            ball_presence_pct: self.ball_present_frames as f32 * inv * 100.0,
            active_tracks: self.active_tracks,
            gpu_name: self.gpu_name.clone(),
            encoder_name: self.encoder_name.clone(),
            decode_mode: self.decode_mode.clone(),
            detector_name: self.detector_name.clone(),
            execution_provider: self.execution_provider.clone(),
        }
    }

    fn build_export_report(
        &self,
        now: Instant,
        retired_current_wave: Vec<(SinkExportReport, bool)>,
        active_sinks: Vec<SinkExportReport>,
        pipeline_delay_frames: u32,
        gpu_timestamps: Option<GpuTimestampReport>,
    ) -> ExportReport {
        let c = &self.cumulative;
        let frames_processed = self.frame_count;
        let frames_rendered = c.frames_rendered;
        let frames_acquired = c.frames_acquired.max(frames_processed);

        let retired_realtime_encode_over_budget = c.retired_realtime_encode_over_budget
            || retired_current_wave.iter().any(|(_, over)| *over);
        let current_wave_start_idx = c.retired_sink_reports.len();
        let active_start_idx = current_wave_start_idx + retired_current_wave.len();
        let has_active_sinks = !active_sinks.is_empty();
        let has_current_wave_sinks = !retired_current_wave.is_empty() || has_active_sinks;

        let mut all_sinks = Vec::with_capacity(active_start_idx + active_sinks.len());
        all_sinks.extend(c.retired_sink_reports.iter().cloned());
        all_sinks.extend(retired_current_wave.into_iter().map(|(r, _)| r));
        all_sinks.extend(active_sinks);

        let s = &c.stages;
        let stages = ExportStageTimings {
            source_wait: s[0].to_stats(),
            upload: s[1].to_stats(),
            detection_per_invocation: c.detection_invocations.to_stats(),
            detection_amortized_ms: c.detection_sum_ns as f64
                / frames_processed.max(1) as f64
                / 1e6,
            tracking: s[2].to_stats(),
            stitch: s[3].to_stats(),
            readback: s[4].to_stats(),
            native_sync: s[5].to_stats(),
            replay: c.replay.to_stats(),
            submit: s[6].to_stats(),
            sink_wait: s[7].to_stats(),
            pacing_wait: s[8].to_stats(),
            unattributed: s[9].to_stats(),
            total: s[10].to_stats(),
            effective_total: s[11].to_stats(),
        };

        let active_run_elapsed = if !c.run_elapsed.is_zero() || c.run_start.is_some() {
            c.run_elapsed.saturating_add(
                c.run_start
                    .map_or(Duration::ZERO, |rs| now.saturating_duration_since(rs)),
            )
        } else {
            self.session_start
                .map_or(Duration::ZERO, |s| now.saturating_duration_since(s))
                .saturating_sub(c.finalize_elapsed)
        };
        let run_ms = active_run_elapsed.as_secs_f64() * 1000.0;
        let finalize_ms = c.finalize_elapsed.as_secs_f64() * 1000.0;
        let run_fps = if run_ms > 0.0 {
            frames_rendered as f64 / (run_ms / 1000.0)
        } else {
            0.0
        };
        let (mut bp_stalls, mut bp_ms, mut pacing_ms) = (0u64, 0.0_f64, 0.0_f64);
        let (mut raw_blocked_stalls, mut raw_blocked_ms, mut total_dropped) = (0u64, 0.0_f64, 0u64);
        let (mut abort_failed, mut abort_dropped, mut any_issue) = (false, false, false);
        for s in &all_sinks {
            bp_stalls = bp_stalls.saturating_add(s.backpressure_stalls);
            bp_ms += s.backpressure_ms;
            pacing_ms += s.pacing_wait_ms;
            raw_blocked_stalls = raw_blocked_stalls.saturating_add(s.raw_blocked_stalls);
            raw_blocked_ms += s.raw_blocked_ms;
            total_dropped = total_dropped.saturating_add(s.frames_dropped);
            if s.error_policy == SinkPolicyKind::Abort {
                abort_failed |= s.health == SinkHealth::Failed;
                abort_dropped |= s.frames_dropped > 0;
            }
            any_issue |= !matches!(s.health, SinkHealth::Healthy | SinkHealth::Finished);
        }
        let total_pacing_wait_ms = pacing_ms.max(c.stages[8].sum_ns as f64 / 1e6);

        let current_primary = select_primary_sink(&all_sinks[current_wave_start_idx..]);
        let frames_submitted = c
            .retired_primary_submitted
            .saturating_add(current_primary.map_or(0, |s| s.frames_submitted));
        let frames_consumed = c
            .retired_primary_consumed
            .saturating_add(current_primary.map_or(0, |s| s.frames_consumed));

        // Scope bottleneck worker/stalls to active sinks (or the just-finished current wave)
        // so retired historical offline encoders never poison a subsequent clean live run.
        let scope = if has_active_sinks {
            &all_sinks[active_start_idx..]
        } else if has_current_wave_sinks {
            &all_sinks[current_wave_start_idx..]
        } else {
            &all_sinks[..]
        };
        let is_threaded = |s: &SinkExportReport, ok_only: bool| {
            s.delivery == SinkDeliveryKind::Threaded
                && s.consume.samples > 0
                && (!ok_only || !matches!(s.health, SinkHealth::Detached | SinkHealth::Failed))
        };
        let best_worker = |slice: &[SinkExportReport], ok_only: bool| {
            slice
                .iter()
                .filter(|s| is_threaded(s, ok_only))
                .map(|s| &s.consume)
                .max_by(|a, b| a.mean_ms.total_cmp(&b.mean_ms))
                .cloned()
        };
        let scoped_worker = best_worker(scope, true);
        let active_enc_ms = scoped_worker.as_ref().map_or(0.0, |w| w.mean_ms);
        let active_bp_stalls: u64 = scope
            .iter()
            .filter(|s| is_threaded(s, true))
            .fold(0u64, |acc, s| acc.saturating_add(s.backpressure_stalls));
        let encode_worker = scoped_worker
            .or_else(|| best_worker(&all_sinks[current_wave_start_idx..], true))
            .or_else(|| best_worker(&all_sinks, true))
            .or_else(|| best_worker(&all_sinks, false));

        let realtime_deadline = self.effective_realtime_deadline();
        let target_period_ms = self
            .nominal_period
            .map_or(0.0, |p| p.as_secs_f64() * 1000.0);
        let encode_over_budget = retired_realtime_encode_over_budget
            || (realtime_deadline
                && frames_rendered > 0
                && target_period_ms > 0.0
                && has_active_sinks
                && active_enc_ms > target_period_ms);
        let active_over_budget = c.realtime_deadline_misses > 0;
        let source_cadence_loss = c.single_source_stall
            || (c.cadence_samples >= 4 && (c.cadence_ratio_sum / c.cadence_samples as f64) > 1.15);
        let realtime_over_budget = active_over_budget || encode_over_budget || source_cadence_loss;

        let health_status = classify_health(
            abort_failed,
            any_issue || total_dropped > 0 || realtime_over_budget,
        );

        let replay_amortized_ms = c.replay.sum_ns as f64 / frames_processed.max(1) as f64 / 1e6;
        let bottleneck = classify_bottleneck_evidence(&BottleneckInputs {
            frames: frames_processed,
            stage_ms: [
                stages.source_wait.mean_ms,
                stages.upload.mean_ms,
                stages.detection_amortized_ms,
                stages.tracking.mean_ms,
                stages.stitch.mean_ms,
                stages.readback.mean_ms,
                stages.native_sync.mean_ms,
                replay_amortized_ms,
                stages.submit.mean_ms,
            ],
            detection_p95_invocation_ms: stages.detection_per_invocation.p95_ms,
            avg_sink_wait_ms: stages.sink_wait.mean_ms,
            avg_pacing_wait_ms: stages.pacing_wait.mean_ms,
            avg_total_ms: stages.total.mean_ms,
            avg_effective_total_ms: stages.effective_total.mean_ms,
            encode_worker_ms: active_enc_ms,
            has_sink_backpressure: active_bp_stalls > 0,
            backpressure_stall_ratio: if frames_processed > 0 {
                active_bp_stalls as f64 / frames_processed as f64
            } else {
                0.0
            },
            source_live: self.source_live,
            realtime_deadline,
            active_over_budget,
            encode_over_budget,
            source_cadence_loss,
        });

        let inv = if frames_processed > 0 {
            1.0 / frames_processed as f64
        } else {
            0.0
        };

        ExportReport {
            schema_version: EXPORT_REPORT_SCHEMA_VERSION,
            frames_acquired,
            frames_rendered,
            frames_discarded_lookahead: c.frames_discarded_lookahead,
            frames_submitted,
            frames_consumed,
            frames_dropped: total_dropped,
            detection_invocations: c.detection_invocations.count,
            detection_interval: c.detection_interval,
            total_detections: self.total_detections,
            detections_per_frame: self.total_detections as f64 * inv,
            ball_presence_pct: self.ball_present_frames as f64 * inv * 100.0,
            run_ms,
            finalize_ms,
            first_output_ms: c.first_output_elapsed.map(|d| d.as_secs_f64() * 1000.0),
            nominal_fps: self.nominal_fps,
            run_fps,
            run_realtime_multiplier: self.nominal_fps.filter(|&f| f > 0.0).map(|f| run_fps / f),
            realtime_deadline,
            pipeline_delay_frames,
            pipeline_delay_ms: self
                .nominal_fps
                .filter(|_| pipeline_delay_frames > 0)
                .map_or(0.0, |fps| f64::from(pipeline_delay_frames) * 1000.0 / fps),
            lookahead_mode: self.lookahead_mode,
            stages,
            encode_worker,
            backpressure_stalls: bp_stalls,
            backpressure_ms: bp_ms,
            pacing_wait_ms: total_pacing_wait_ms,
            raw_blocked_stalls,
            raw_blocked_ms,
            sinks: all_sinks,
            bottleneck,
            health: SessionHealth {
                status: health_status,
                recording_unaffected: !abort_failed && !abort_dropped,
                sink_frames_dropped: total_dropped,
                deadline_misses: self.deadline_misses,
            },
            gpu_name: self.gpu_name.clone(),
            encoder_name: self.encoder_name.clone(),
            decode_mode: self.decode_mode.clone(),
            detector_name: self.detector_name.clone(),
            execution_provider: self.execution_provider.clone(),
            model_class: c.model_class.map(str::to_string),
            gpu_timestamps,
            upstream: c.upstream,
        }
    }
}

fn classify_health(abort_failed: bool, degraded: bool) -> SessionHealthStatus {
    if abort_failed {
        SessionHealthStatus::Failed
    } else if degraded {
        SessionHealthStatus::Degraded
    } else {
        SessionHealthStatus::Healthy
    }
}

fn select_primary_sink(sinks: &[SinkExportReport]) -> Option<&SinkExportReport> {
    sinks
        .iter()
        .find(|s| s.error_policy == SinkPolicyKind::Abort)
        .or_else(|| sinks.first())
}

fn period_from_fps(fps: f64) -> Option<Duration> {
    if !(fps.is_finite() && fps > 0.0) {
        return None;
    }
    let period = Duration::try_from_secs_f64(1.0 / fps).ok()?;
    (!period.is_zero()).then_some(period)
}

fn effective_total(timing: FrameTiming) -> Duration {
    timing.total.saturating_sub(timing.pacing_wait)
}

fn active_work(timing: FrameTiming) -> Duration {
    effective_total(timing).saturating_sub(timing.source_wait)
}

fn frame_missed_deadline(timing: FrameTiming, period: Duration) -> bool {
    active_work(timing) > period
}

struct BottleneckInputs {
    frames: u64,
    /// Mean durations (ms) in order: Source, Upload, Detection, Tracking, Stitch, Readback, NativeSync, Replay, Submit.
    stage_ms: [f64; 9],
    detection_p95_invocation_ms: f64,
    avg_sink_wait_ms: f64,
    avg_pacing_wait_ms: f64,
    avg_total_ms: f64,
    avg_effective_total_ms: f64,
    encode_worker_ms: f64,
    has_sink_backpressure: bool,
    backpressure_stall_ratio: f64,
    source_live: bool,
    realtime_deadline: bool,
    active_over_budget: bool,
    encode_over_budget: bool,
    source_cadence_loss: bool,
}

fn classify_bottleneck_evidence(i: &BottleneckInputs) -> PipelineBottleneck {
    use PipelineBottleneck as B;
    if i.frames == 0 {
        return B::Unknown;
    }

    const KINDS: [B; 9] = [
        B::Source,
        B::Upload,
        B::Detection,
        B::Tracking,
        B::Stitch,
        B::Readback,
        B::NativeSync,
        B::Replay,
        B::Submit,
    ];
    let main_stages: [(B, f64); 9] = std::array::from_fn(|k| (KINDS[k], i.stage_ms[k]));
    let stage_sum = i.stage_ms.iter().sum::<f64>() + i.avg_sink_wait_ms;
    let denom = if i.avg_effective_total_ms > 0.0 {
        i.avg_effective_total_ms
    } else {
        stage_sum
    };
    let wall_denom = i.avg_total_ms.max(denom);
    if wall_denom <= 0.0 && i.encode_worker_ms <= 0.0 {
        return B::Unknown;
    }

    let meaningful_bp = i.has_sink_backpressure
        && denom > 0.0
        && (i.avg_sink_wait_ms / denom >= 0.05
            || (i.backpressure_stall_ratio >= 0.05 && i.avg_sink_wait_ms / denom >= 0.01));

    // 1. Real-time budget violations take precedence over raw time-share ratios.
    if i.encode_over_budget {
        return B::Sink;
    }
    let max_stage = |slice: &[(B, f64)]| {
        slice
            .iter()
            .copied()
            .chain(std::iter::once((B::Sink, i.avg_sink_wait_ms)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, ms)| *ms > 0.0)
            .map(|(k, _)| k)
    };
    if i.active_over_budget {
        let max_non_sink = i.stage_ms[1..].iter().copied().fold(0.0_f64, f64::max);
        if meaningful_bp && i.encode_worker_ms >= denom * 0.75 && i.encode_worker_ms > max_non_sink
        {
            return B::Sink;
        }
        if let Some(kind) = max_stage(&main_stages[1..]) {
            return kind;
        }
    }
    if i.source_cadence_loss
        && let Some(kind) = max_stage(&main_stages)
    {
        return kind;
    }

    // 2. Healthy live-source or actively paced streaming runs are paced, not starved.
    let pacing_share = if wall_denom > 0.0 {
        i.avg_pacing_wait_ms / wall_denom
    } else {
        0.0
    };
    if (i.realtime_deadline && (i.source_live || pacing_share >= 0.15))
        || (pacing_share >= 0.35 && !meaningful_bp)
    {
        return B::Paced;
    }
    if denom <= 0.0 {
        return if i.encode_worker_ms > 0.0 {
            B::Sink
        } else {
            B::Unknown
        };
    }

    // 3. Offline / unpaced throughput-limited pipeline.
    let (best_kind, best_ms) = main_stages
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    if i.avg_sink_wait_ms / denom >= 0.35
        || (meaningful_bp && i.encode_worker_ms >= denom * 0.75 && i.encode_worker_ms > best_ms)
    {
        return B::Sink;
    }
    if best_ms / denom >= 0.40 {
        return best_kind;
    }
    if best_kind == B::Detection
        && i.stage_ms[2] / denom >= 0.25
        && i.detection_p95_invocation_ms > denom * 1.5
    {
        return B::Detection;
    }
    B::Balanced
}

/// Point-in-time live rolling telemetry snapshot (256-frame rolling window).
#[derive(Debug, Clone, serde::Serialize)]
pub struct TelemetrySnapshot {
    /// Total completed output frames processed by the session.
    pub frames_processed: u64,
    /// Wall time since the session started.
    #[serde(with = "duration_secs")]
    pub elapsed: Duration,
    /// Cumulative average frames per second.
    pub fps_average: f32,
    /// Recent rolling-window frames per second.
    pub fps_recent: f32,
    /// Whether real-time frame-period deadline enforcement is active (live/streaming vs offline batch).
    pub realtime_deadline: bool,
    /// Nominal source frame period in milliseconds (`0.0` if nominal FPS is unknown).
    pub target_frame_period_ms: f32,
    /// Percentage of recent rolling-window frames that missed the nominal frame period.
    pub deadline_miss_pct: f32,
    /// Fixed structural pipeline delay in frames (`lookahead + delivery_ring`).
    pub pipeline_delay_frames: u32,
    /// Fixed structural pipeline delay in milliseconds at the nominal source rate.
    pub pipeline_delay_ms: f32,
    /// Active lookahead execution strategy resolved for this session.
    pub lookahead_mode: crate::lookahead::LookaheadMode,
    /// Primary throughput limiter in the recent rolling window.
    pub bottleneck: PipelineBottleneck,
    /// Mean wait in `FrameSource::next_frame` (ms).
    pub avg_source_wait_ms: f32,
    /// Mean native staging / host upload work (ms).
    pub avg_upload_ms: f32,
    /// Mean detection time per frame (ms).
    pub avg_detection_ms: f32,
    /// Mean tracking, panning, and coverage time (ms).
    pub avg_tracking_ms: f32,
    /// Mean stitch render encoding or CPU stitch time (ms).
    pub avg_stitch_ms: f32,
    /// Mean GPU readback / conversion or CPU NV12 time (ms, excludes native sync).
    pub avg_readback_ms: f32,
    /// Mean native GPU interop completion wait (ms).
    pub avg_native_sync_ms: f32,
    /// Mean stacked replay packing or encoding time (ms).
    pub avg_replay_ms: f32,
    /// Mean active synchronous sink delivery work (ms).
    pub avg_submit_ms: f32,
    /// Mean blocking backpressure wait on full sink queues (ms).
    pub avg_sink_wait_ms: f32,
    /// Mean deliberate pacing wait per frame (ms).
    pub avg_pacing_wait_ms: f32,
    /// Mean unattributed host-thread residual per frame (ms).
    pub avg_unattributed_ms: f32,
    /// Mean total attributed pipeline-thread time per frame (ms).
    pub avg_total_ms: f32,
    /// 99th-percentile attributed pipeline-thread time (ms).
    pub p99_total_ms: f32,
    /// Largest recent-window overlapped consume time among threaded sinks (ms).
    pub avg_encode_worker_ms: f32,
    /// Total backpressure stalls across all threaded sinks.
    pub backpressure_stalls: u64,
    /// Cumulative time blocked on sink backpressure (ms).
    pub backpressure_ms: f32,
    /// Per-sink telemetry and health snapshots.
    pub sinks: Vec<SinkTelemetry>,
    /// Aggregated session health and recording isolation status.
    pub health: SessionHealth,
    /// Sum of cached mapped detections across frames.
    pub total_detections: u64,
    /// Mean mapped detections per processed frame.
    pub detections_per_frame: f32,
    /// Percentage of processed frames with an active ball track.
    pub ball_presence_pct: f32,
    /// Active player tracks on the most recent frame.
    pub active_tracks: u32,
    /// Active GPU or software renderer label.
    pub gpu_name: String,
    /// Active encoder label, if configured.
    pub encoder_name: Option<String>,
    /// Active decode mode label, if configured.
    pub decode_mode: Option<String>,
    /// Active detector backend name, if configured.
    pub detector_name: Option<String>,
    /// Active AI inference execution provider (e.g. `"TensorRT"`, `"CUDA"`, `"CPU (fallback)"`).
    pub execution_provider: Option<String>,
}

mod duration_secs {
    pub fn serialize<S: serde::Serializer>(
        d: &std::time::Duration,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        s.serialize_f64(d.as_secs_f64())
    }
}

/// End-of-session summary formatter.
pub struct SessionSummary {
    /// Snapshot to format.
    pub snapshot: TelemetrySnapshot,
}

impl fmt::Display for SessionSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = &self.snapshot;
        writeln!(f, "--- Session Summary ---")?;
        writeln!(
            f,
            "Frames:      {} processed ({:.1}s, {:.1} avg / {:.1} recent fps)",
            s.frames_processed,
            s.elapsed.as_secs_f64(),
            s.fps_average,
            s.fps_recent
        )?;
        if s.pipeline_delay_frames > 0 || s.pipeline_delay_ms > 0.0 {
            writeln!(
                f,
                "Delay:       {:.1} ms ({} frames fixed)",
                s.pipeline_delay_ms, s.pipeline_delay_frames
            )?;
        }
        writeln!(
            f,
            "Bottleneck:  {} | Health: {} (recording_unaffected={})",
            s.bottleneck, s.health.status, s.health.recording_unaffected
        )?;
        if s.realtime_deadline && s.target_frame_period_ms > 0.0 {
            writeln!(
                f,
                "Deadline:    {:.1} ms target | {} misses ({:.1}% recent)",
                s.target_frame_period_ms, s.health.deadline_misses, s.deadline_miss_pct
            )?;
        }
        writeln!(f, "GPU:         {}", s.gpu_name)?;
        if let Some(enc) = &s.encoder_name {
            writeln!(f, "Encoder:     {enc}")?;
        }
        if let Some(dec) = &s.decode_mode {
            writeln!(f, "Decode:      {dec}")?;
        }
        match (&s.detector_name, &s.execution_provider) {
            (Some(det), Some(ep)) if det != ep => writeln!(f, "Detector:    {det} ({ep})")?,
            (Some(det), _) => writeln!(f, "Detector:    {det}")?,
            (None, Some(ep)) => writeln!(f, "Detector:    {ep}")?,
            (None, None) => {}
        }
        write!(
            f,
            "Stages (ms): src={:.1} up={:.1} det={:.1} trk={:.1} stitch={:.1} rb={:.1}",
            s.avg_source_wait_ms,
            s.avg_upload_ms,
            s.avg_detection_ms,
            s.avg_tracking_ms,
            s.avg_stitch_ms,
            s.avg_readback_ms,
        )?;
        if s.avg_native_sync_ms > 0.0 {
            write!(f, " nsync={:.1}", s.avg_native_sync_ms)?;
        }
        if s.avg_replay_ms > 0.05 {
            write!(f, " replay={:.1}", s.avg_replay_ms)?;
        }
        write!(
            f,
            " sub={:.1} wait={:.1}",
            s.avg_submit_ms, s.avg_sink_wait_ms
        )?;
        if s.avg_unattributed_ms > 0.05 {
            write!(f, " other={:.1}", s.avg_unattributed_ms)?;
        }
        writeln!(
            f,
            " | total={:.1} p99={:.1}",
            s.avg_total_ms, s.p99_total_ms
        )?;
        for k in &s.sinks {
            write!(
                f,
                "  Sink {}: {} ({}/{} frames",
                k.name, k.health, k.frames_consumed, k.frames_submitted
            )?;
            if k.delivery == SinkDeliveryKind::Threaded {
                write!(f, ", worker {:.1} ms", k.avg_consume_ms)?;
            }
            if k.frames_dropped > 0 {
                write!(f, ", {} dropped", k.frames_dropped)?;
            }
            if k.backpressure_stalls > 0 {
                write!(
                    f,
                    ", {} stalls/{:.1} ms",
                    k.backpressure_stalls, k.backpressure_ms
                )?;
            }
            write!(f, ")")?;
            if let Some(err) = &k.last_error {
                write!(f, " - {err}")?;
            }
            writeln!(f)?;
        }
        if s.total_detections > 0 {
            writeln!(
                f,
                "Detection:   {:.1}/frame, ball {:.0}%",
                s.detections_per_frame, s.ball_presence_pct
            )?;
        }
        Ok(())
    }
}

/// Receives periodic telemetry snapshots from a [`Session`](crate::session::Session).
pub trait TelemetrySink: Send {
    /// Handle one telemetry snapshot emitted by a session.
    fn on_snapshot(&mut self, snapshot: &TelemetrySnapshot);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_sink(
        name: &str,
        p: SinkPolicyKind,
        h: SinkHealth,
        ms: f32,
        bp: bool,
        drop: u64,
    ) -> SinkTelemetry {
        SinkTelemetry {
            name: name.into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: p,
            health: h,
            frames_submitted: 32,
            frames_consumed: 32 - drop,
            frames_dropped: drop,
            queue_depth: 0,
            queue_capacity: 2,
            avg_consume_ms: ms,
            backpressure_stalls: u64::from(bp),
            backpressure_ms: if bp { 2.0 } else { 0.0 },
            backpressure_recent: bp,
            last_error: matches!(h, SinkHealth::Failed | SinkHealth::Detached)
                .then(|| "err".into()),
        }
    }

    #[test]
    fn telemetry_tracks_stages_cadence_delay_bottleneck_and_health() {
        let mut tc = TelemetryCollector::new();
        tc.set_gpu_name("Test GPU".into());
        tc.set_nominal_fps(30.0);
        let t0 = Instant::now();
        tc.session_start = Some(t0);
        for i in 1..=300u64 {
            let timing = FrameTiming {
                source_wait: Duration::from_millis(2),
                detection: Duration::from_millis(if i % 4 == 0 { 8 } else { 0 }),
                stitch: Duration::from_millis(2),
                sink_wait: Duration::from_millis(2),
                total: Duration::from_millis(12),
                ..Default::default()
            };
            tc.record_frame_at(timing, t0 + Duration::from_millis(i * 12));
            tc.record_detections(2, 10, i % 2 == 0);
        }
        let s = tc.build_snapshot(
            t0 + Duration::from_millis(3600),
            vec![
                mk_sink(
                    "rec",
                    SinkPolicyKind::Abort,
                    SinkHealth::Healthy,
                    11.5,
                    true,
                    0,
                ),
                mk_sink(
                    "rtmp",
                    SinkPolicyKind::Detach,
                    SinkHealth::Detached,
                    40.0,
                    false,
                    3,
                ),
            ],
            6,
        );
        assert_eq!(
            (s.frames_processed, s.bottleneck, s.health.status),
            (300, PipelineBottleneck::Sink, SessionHealthStatus::Degraded)
        );
        assert!(
            (s.avg_detection_ms - 2.0).abs() < 0.1 && (s.pipeline_delay_ms - 200.0).abs() < 0.1
        );
        assert!(
            (s.avg_encode_worker_ms - 11.5).abs() < 0.01
                && s.health.recording_unaffected
                && s.health.sink_frames_dropped == 3
        );
        let failed = tc.build_snapshot(
            t0 + Duration::from_millis(3600),
            vec![mk_sink(
                "rec",
                SinkPolicyKind::Abort,
                SinkHealth::Failed,
                5.0,
                false,
                1,
            )],
            0,
        );
        assert!(
            failed.health.status == SessionHealthStatus::Failed
                && !failed.health.recording_unaffected
        );
        let text = format!("{}", SessionSummary { snapshot: s });
        assert!(
            text.contains("Test GPU")
                && text.contains("Bottleneck:  sink")
                && text.contains("Delay:")
        );
    }

    #[test]
    fn realtime_deadline_misses_degrade_health_and_prevent_balanced_misclassification() {
        // 1. Live 60 Hz session with evenly split stages (each < 40% of total) exceeding
        //    the 16.67 ms period must NOT report Healthy or Balanced.
        let mut live = TelemetryCollector::new();
        live.set_gpu_name("Test GPU".into());
        live.set_nominal_fps(60.0);
        live.set_realtime_deadline(true);
        live.set_detector("ort-cuda".into(), "TensorRT".into());
        let t0 = Instant::now();
        live.session_start = Some(t0);
        for i in 1..=30u64 {
            // Upload=7.5ms (37.5%), Readback=6.5ms (32.5%), Submit=6.0ms (30%) -> total=20ms > 16.67ms.
            let timing = FrameTiming {
                upload: Duration::from_micros(7_500),
                readback: Duration::from_micros(6_500),
                submit: Duration::from_micros(6_000),
                total: Duration::from_millis(20),
                ..Default::default()
            };
            live.record_frame_at(timing, t0 + Duration::from_millis(i * 20));
        }
        let snap = live.build_snapshot(t0 + Duration::from_millis(600), Vec::new(), 2);
        assert_eq!(snap.health.status, SessionHealthStatus::Degraded);
        assert_eq!(snap.health.deadline_misses, 30);
        assert!((snap.deadline_miss_pct - 100.0).abs() < 0.01);
        assert_eq!(snap.bottleneck, PipelineBottleneck::Upload);
        assert!(snap.health.recording_unaffected);
        let summary = format!("{}", SessionSummary { snapshot: snap });
        assert!(
            summary.contains("Health: degraded")
                && summary.contains("Bottleneck:  upload")
                && summary.contains("Deadline:    16.7 ms target | 30 misses (100.0% recent)")
                && summary.contains("Detector:    ort-cuda (TensorRT)"),
            "{summary}"
        );

        // 2. Offline batch mode with identical slow timings keeps Healthy status while still
        //    tracking deadline_misses truthfully as an informational metric.
        let mut batch = TelemetryCollector::new();
        batch.set_nominal_fps(60.0);
        batch.session_start = Some(t0);
        for i in 1..=30u64 {
            let timing = FrameTiming {
                upload: Duration::from_micros(7_500),
                readback: Duration::from_micros(6_500),
                submit: Duration::from_micros(6_000),
                total: Duration::from_millis(20),
                ..Default::default()
            };
            batch.record_frame_at(timing, t0 + Duration::from_millis(i * 20));
        }
        let batch_snap = batch.build_snapshot(t0 + Duration::from_millis(600), Vec::new(), 2);
        assert_eq!(batch_snap.health.status, SessionHealthStatus::Healthy);
        assert_eq!(batch_snap.bottleneck, PipelineBottleneck::Balanced);
        assert_eq!(batch_snap.health.deadline_misses, 30);

        // 3. Healthy live 60 Hz stream with normal arrival wait (within 10% jitter) stays Healthy.
        let mut paced = TelemetryCollector::new();
        paced.set_nominal_fps(60.0);
        paced.set_realtime_deadline(true);
        paced.session_start = Some(t0);
        for i in 1..=30u64 {
            let timing = FrameTiming {
                source_wait: Duration::from_micros(13_500),
                stitch: Duration::from_micros(2_000),
                readback: Duration::from_micros(1_500),
                total: Duration::from_micros(17_000), // 17.0 ms < 1.1 * 16.67 ms
                ..Default::default()
            };
            paced.record_frame_at(timing, t0 + Duration::from_micros(i * 16_667));
        }
        let paced_snap = paced.build_snapshot(t0 + Duration::from_millis(500), Vec::new(), 2);
        assert_eq!(paced_snap.health.status, SessionHealthStatus::Healthy);
        assert_eq!(paced_snap.health.deadline_misses, 0);

        // 4. Live session whose threaded encoder exceeds the frame period flags Degraded + Sink.
        let enc_over = paced.build_snapshot(
            t0 + Duration::from_millis(500),
            vec![mk_sink(
                "rec",
                SinkPolicyKind::Abort,
                SinkHealth::Healthy,
                22.0,
                false,
                0,
            )],
            2,
        );
        assert_eq!(enc_over.health.status, SessionHealthStatus::Degraded);
        assert_eq!(enc_over.bottleneck, PipelineBottleneck::Sink);

        // 5. A transient early deadline miss recovers once it rolls out of TELEMETRY_WINDOW,
        //    while preserving cumulative health.deadline_misses.
        let mut recov = TelemetryCollector::new();
        recov.set_nominal_fps(60.0);
        recov.set_realtime_deadline(true);
        recov.session_start = Some(t0);
        recov.record_frame_at(
            FrameTiming {
                detection: Duration::from_millis(40),
                total: Duration::from_millis(40),
                ..Default::default()
            },
            t0 + Duration::from_millis(40),
        );
        assert_eq!(
            recov
                .build_snapshot(t0 + Duration::from_millis(40), Vec::new(), 0)
                .health
                .status,
            SessionHealthStatus::Degraded
        );
        for i in 1..=(TELEMETRY_WINDOW as u64) {
            recov.record_frame_at(
                FrameTiming {
                    source_wait: Duration::from_millis(12),
                    stitch: Duration::from_millis(2),
                    total: Duration::from_millis(14),
                    ..Default::default()
                },
                t0 + Duration::from_millis(40 + i * 16),
            );
        }
        let recov_snap = recov.build_snapshot(
            t0 + Duration::from_millis(40 + TELEMETRY_WINDOW as u64 * 16),
            Vec::new(),
            0,
        );
        assert_eq!(recov_snap.health.status, SessionHealthStatus::Healthy);
        assert_eq!(recov_snap.health.deadline_misses, 1);
        assert_eq!(recov_snap.deadline_miss_pct, 0.0);
    }

    #[test]
    fn alternating_live_cadence_stays_healthy_while_over_budget_active_work_beats_source_dominance()
    {
        let t0 = Instant::now();

        // 1. Healthy 50 fps live capture (20 ms period) alternating 2 ms / 8 ms active work
        //    with 18 ms / 12 ms source wait -> totals alternate 26 ms and 14 ms (mean 20 ms).
        //    Every frame beats its 20 ms deadline: 0 misses and Healthy at every sample count.
        let mut alt = TelemetryCollector::new();
        alt.set_nominal_fps(50.0);
        alt.set_source_live(true);
        alt.session_start = Some(t0);
        let mut elapsed_ms = 0u64;
        for i in 0..30u64 {
            let (wait_ms, work_ms) = if i % 2 == 0 { (18, 8) } else { (12, 2) };
            let total_ms = wait_ms + work_ms;
            elapsed_ms += total_ms;
            alt.record_frame_at(
                FrameTiming {
                    source_wait: Duration::from_millis(wait_ms),
                    stitch: Duration::from_millis(work_ms),
                    total: Duration::from_millis(total_ms),
                    ..Default::default()
                },
                t0 + Duration::from_millis(elapsed_ms),
            );
            let snap = alt.build_snapshot(t0 + Duration::from_millis(elapsed_ms), Vec::new(), 0);
            assert_eq!(
                snap.health.status,
                SessionHealthStatus::Healthy,
                "false degrade at frame {}",
                i + 1
            );
            assert_eq!(snap.health.deadline_misses, 0);
            assert_eq!(snap.deadline_miss_pct, 0.0);
        }

        // 2. Genuine sustained source cadence loss (50 fps camera delivering 25 fps: 35 ms wait,
        //    5 ms work) degrades health with Bottleneck::Source and 0 processing deadline misses.
        let mut stalled = TelemetryCollector::new();
        stalled.set_nominal_fps(50.0);
        stalled.set_source_live(true);
        stalled.session_start = Some(t0);
        for i in 1..=8u64 {
            stalled.record_frame_at(
                FrameTiming {
                    source_wait: Duration::from_millis(35),
                    stitch: Duration::from_millis(5),
                    total: Duration::from_millis(40),
                    ..Default::default()
                },
                t0 + Duration::from_millis(i * 40),
            );
        }
        let stalled_snap = stalled.build_snapshot(t0 + Duration::from_millis(320), Vec::new(), 0);
        assert_eq!(stalled_snap.health.status, SessionHealthStatus::Degraded);
        assert_eq!(stalled_snap.bottleneck, PipelineBottleneck::Source);
        assert_eq!(stalled_snap.health.deadline_misses, 0);

        // 3. 60 fps live capture where 20 ms source_wait (50% of 40 ms total) coexists with
        //    over-budget active work (12 ms detection + 8 ms stitch = 20 ms > 16.67 ms) must
        //    classify Bottleneck::Detection rather than letting 40% dominance report Source.
        let mut over = TelemetryCollector::new();
        over.set_nominal_fps(60.0);
        over.set_source_live(true);
        over.session_start = Some(t0);
        for i in 1..=10u64 {
            over.record_frame_at(
                FrameTiming {
                    source_wait: Duration::from_millis(20),
                    detection: Duration::from_millis(12),
                    stitch: Duration::from_millis(8),
                    total: Duration::from_millis(40),
                    ..Default::default()
                },
                t0 + Duration::from_millis(i * 40),
            );
        }
        let over_snap = over.build_snapshot(t0 + Duration::from_millis(400), Vec::new(), 0);
        assert_eq!(over_snap.health.status, SessionHealthStatus::Degraded);
        assert_eq!(over_snap.bottleneck, PipelineBottleneck::Detection);
        assert_eq!(over_snap.health.deadline_misses, 10);

        // 4. Healthy file-to-SRT/RTMP paced stream: deliberate sink pacing wait (~15 ms) is
        //    recorded in `pacing_wait` (excluded from active work & cadence) while encode worker
        //    time (~1.5 ms) stays well within budget -> Healthy with 0 misses.
        let mut srt = TelemetryCollector::new();
        srt.set_nominal_fps(60.0);
        srt.set_realtime_deadline(true);
        srt.session_start = Some(t0);
        for i in 1..=16u64 {
            srt.record_frame_at(
                FrameTiming {
                    source_wait: Duration::from_micros(200),
                    stitch: Duration::from_millis(2),
                    pacing_wait: Duration::from_millis(15),
                    total: Duration::from_micros(17_200),
                    ..Default::default()
                },
                t0 + Duration::from_micros(i * 17_200),
            );
        }
        let srt_snap = srt.build_snapshot(
            t0 + Duration::from_millis(280),
            vec![mk_sink(
                "hevc_nvenc",
                SinkPolicyKind::Abort,
                SinkHealth::Healthy,
                1.5,
                false,
                0,
            )],
            2,
        );
        assert_eq!(srt_snap.health.status, SessionHealthStatus::Healthy);
        assert_eq!(srt_snap.health.deadline_misses, 0);

        // 5. Paced outputs must NOT hide sustained source slowdown: a 50 fps live source
        //    (20 ms period) delivering 25 fps (35 ms source_wait + 5 ms active work) into a
        //    paced network sink (0 ms pacing sleep) must report Degraded + Bottleneck::Source.
        let mut slow_live_paced = TelemetryCollector::new();
        slow_live_paced.set_nominal_fps(50.0);
        slow_live_paced.set_source_live(true);
        slow_live_paced.set_realtime_deadline(true);
        slow_live_paced.session_start = Some(t0);
        for i in 1..=8u64 {
            slow_live_paced.record_frame_at(
                FrameTiming {
                    source_wait: Duration::from_millis(35),
                    stitch: Duration::from_millis(5),
                    pacing_wait: Duration::ZERO,
                    total: Duration::from_millis(40),
                    ..Default::default()
                },
                t0 + Duration::from_millis(i * 40),
            );
        }
        let slow_snap = slow_live_paced.build_snapshot(
            t0 + Duration::from_millis(320),
            vec![mk_sink(
                "srt_enc",
                SinkPolicyKind::Abort,
                SinkHealth::Healthy,
                1.5,
                false,
                0,
            )],
            2,
        );
        assert_eq!(slow_snap.health.status, SessionHealthStatus::Degraded);
        assert_eq!(slow_snap.bottleneck, PipelineBottleneck::Source);
        assert_eq!(slow_snap.health.deadline_misses, 0);

        // 6. Pacing wait alongside unpaced sink backpressure preserves Sink bottleneck and miss.
        let mut mixed = TelemetryCollector::new();
        mixed.set_nominal_fps(60.0);
        mixed.set_realtime_deadline(true);
        mixed.session_start = Some(t0);
        for i in 1..=8u64 {
            mixed.record_frame_at(
                FrameTiming {
                    source_wait: Duration::from_millis(1),
                    stitch: Duration::from_millis(2),
                    pacing_wait: Duration::from_millis(5),
                    sink_wait: Duration::from_millis(25),
                    total: Duration::from_millis(33),
                    ..Default::default()
                },
                t0 + Duration::from_millis(i * 33),
            );
        }
        let mixed_snap = mixed.build_snapshot(
            t0 + Duration::from_millis(264),
            vec![
                mk_sink(
                    "paced_stream",
                    SinkPolicyKind::Detach,
                    SinkHealth::Healthy,
                    1.5,
                    false,
                    0,
                ),
                mk_sink(
                    "stalled_rec",
                    SinkPolicyKind::Abort,
                    SinkHealth::Healthy,
                    25.0,
                    true,
                    0,
                ),
            ],
            2,
        );
        assert_eq!(mixed_snap.health.status, SessionHealthStatus::Degraded);
        assert_eq!(mixed_snap.bottleneck, PipelineBottleneck::Sink);
        assert_eq!(mixed_snap.health.deadline_misses, 8);
    }

    #[test]
    fn fps_validation_and_session_reuse_never_panic_or_reclassify_history() {
        let t0 = Instant::now();
        let mut tc = TelemetryCollector::new();

        // Valid FPS followed by extreme or invalid values must clear nominal_fps without panicking.
        tc.set_nominal_fps(60.0);
        assert!(tc.snapshot().target_frame_period_ms > 0.0);
        for bad in [
            1e-20,
            1e12,
            0.0,
            -30.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            tc.set_nominal_fps(60.0);
            tc.set_nominal_fps(bad);
            let snap = tc.snapshot();
            assert_eq!(snap.target_frame_period_ms, 0.0, "bad fps={bad}");
            assert_eq!(snap.pipeline_delay_ms, 0.0, "bad fps={bad}");
        }

        // Changing 30 -> 60 fps resets rolling windows while preserving lifetime counters,
        // so neither prior 20 ms frames nor a prior 20 ms encode average trigger over-budget.
        tc.set_nominal_fps(30.0);
        tc.set_source_live(true);
        tc.session_start = Some(t0);
        for i in 1..=10u64 {
            tc.record_frame_at(
                FrameTiming {
                    stitch: Duration::from_millis(20),
                    total: Duration::from_millis(20),
                    ..Default::default()
                },
                t0 + Duration::from_millis(i * 20),
            );
        }
        let enc_20ms = vec![mk_sink(
            "enc",
            SinkPolicyKind::Abort,
            SinkHealth::Healthy,
            20.0,
            false,
            0,
        )];
        assert_eq!(
            tc.build_snapshot(t0 + Duration::from_millis(200), enc_20ms.clone(), 0)
                .health
                .status,
            SessionHealthStatus::Healthy
        );
        tc.set_nominal_fps(60.0);
        let after_fps_change = tc.build_snapshot(t0 + Duration::from_millis(200), enc_20ms, 0);
        assert_eq!(after_fps_change.frames_processed, 10);
        assert_eq!(after_fps_change.health.deadline_misses, 0);
        assert_eq!(after_fps_change.deadline_miss_pct, 0.0);
        assert_eq!(after_fps_change.health.status, SessionHealthStatus::Healthy);

        // Offline run with misses -> live run reuse resets the rolling live health window
        // while preserving cumulative lifetime deadline_misses.
        let mut reuse = TelemetryCollector::new();
        reuse.set_nominal_fps(60.0);
        reuse.session_start = Some(t0);
        for i in 1..=6u64 {
            reuse.record_frame_at(
                FrameTiming {
                    stitch: Duration::from_millis(25),
                    total: Duration::from_millis(25),
                    ..Default::default()
                },
                t0 + Duration::from_millis(i * 25),
            );
        }
        let offline_before = reuse.build_snapshot(t0 + Duration::from_millis(150), Vec::new(), 0);
        assert_eq!(offline_before.health.status, SessionHealthStatus::Healthy);
        assert_eq!(offline_before.health.deadline_misses, 6);
        assert!((offline_before.deadline_miss_pct - 100.0).abs() < 0.01);

        // Transitioning offline -> live clears the rolling window so stale offline misses do
        // not poison the new live run's health status.
        reuse.set_source_live(true);
        let live_clean = reuse.build_snapshot(t0 + Duration::from_millis(150), Vec::new(), 0);
        assert!(live_clean.realtime_deadline);
        assert_eq!(live_clean.health.status, SessionHealthStatus::Healthy);
        assert_eq!(live_clean.health.deadline_misses, 6);
        assert_eq!(live_clean.deadline_miss_pct, 0.0);

        // Switching back to offline clears source_live without clearing explicit streaming mode.
        reuse.set_source_live(false);
        let offline_after = reuse.build_snapshot(t0 + Duration::from_millis(150), Vec::new(), 0);
        assert!(!offline_after.realtime_deadline);
        reuse.set_realtime_deadline(true);
        let stream_snap = reuse.build_snapshot(t0 + Duration::from_millis(150), Vec::new(), 0);
        assert!(stream_snap.realtime_deadline);
    }

    fn exp_sink(n: u64, ms: f64, st: u64, bp: f64, pw: f64) -> SinkExportReport {
        SinkExportReport {
            name: "s".into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: SinkPolicyKind::Abort,
            health: SinkHealth::Finished,
            frames_submitted: n,
            frames_consumed: n,
            frames_dropped: 0,
            queue_capacity: 2,
            max_queue_depth: 2,
            consume: StageTimingStats {
                samples: n,
                mean_ms: ms,
                p50_ms: ms,
                p95_ms: ms,
                p99_ms: ms,
                max_ms: ms,
            },
            backpressure_stalls: st,
            backpressure_ms: bp,
            pacing_wait_ms: pw,
            raw_blocked_stalls: st,
            raw_blocked_ms: bp + pw,
        }
    }

    fn ft_us(v: [u64; 7]) -> FrameTiming {
        let us = Duration::from_micros;
        FrameTiming {
            source_wait: us(v[0]),
            stitch: us(v[1]),
            readback: us(v[2]),
            native_sync: us(v[3]),
            sink_wait: us(v[4]),
            pacing_wait: us(v[5]),
            total: us(v[6]),
            output_delivered: true,
            ..Default::default()
        }
    }

    #[test]
    fn export_report_distribution_shift_and_histogram_accuracy() {
        let (mut tc, t0, mut cur) = (TelemetryCollector::new(), Instant::now(), 0u64);
        tc.set_nominal_fps(30.0);
        tc.set_detection_interval(4);
        tc.begin_run(t0);
        for i in 0..1024u64 {
            let (det, st, rb, ns, tot) = match (i < 768, i % 4 == 0) {
                (true, true) => (4, 8, 5, 2, 20),
                (true, false) => (0, 12, 5, 2, 20),
                (false, true) => (1, 2, 1, 1, 5),
                (false, false) => (0, 3, 1, 1, 5),
            };
            cur += tot;
            tc.record_frame_acquired();
            let mut ft = ft_us([0, st * 1000, rb * 1000, ns * 1000, 0, 0, tot * 1000]);
            ft.detection = Duration::from_millis(det);
            ft.detection_ran = i % 4 == 0;
            tc.record_frame_at(ft, t0 + Duration::from_millis(cur));
        }
        tc.finish_run(Duration::from_millis(cur));
        let end = t0 + Duration::from_millis(cur);
        let roll = tc.build_snapshot(end, Vec::new(), 0);
        let r = tc.build_export_report(end, Vec::new(), Vec::new(), 0, None);
        assert!((roll.avg_total_ms - 5.0).abs() < 0.05 && (roll.p99_total_ms - 5.0).abs() < 0.05);
        assert_eq!((r.frames_acquired, r.frames_rendered), (1024, 1024));
        assert_eq!(r.detection_invocations, 256);
        let st = &r.stages;
        assert!((st.total.mean_ms - 16.25).abs() < 0.01 && (st.total.max_ms - 20.0).abs() < 0.01);
        assert!((st.total.p50_ms - 20.0).abs() < 0.5 && (st.total.p99_ms - 20.0).abs() < 0.5);
        assert!(
            (st.readback.mean_ms - 4.0).abs() < 0.01
                && (st.native_sync.mean_ms - 1.75).abs() < 0.01
        );
        assert!((st.unattributed.mean_ms - 0.75).abs() < 0.01);
        assert!((st.detection_per_invocation.mean_ms - 3.25).abs() < 0.01);
        assert!((st.detection_amortized_ms - 0.8125).abs() < 0.01);

        for us in [1u64, 15, 250, 1_500, 16_667, 125_000, 1_500_000, 60_000_000] {
            let mut acc = StageAccumulator::new();
            acc.push(Duration::from_nanos(us * 500));
            for _ in 0..99 {
                acc.push(Duration::from_micros(us));
            }
            acc.push(Duration::from_nanos(us * 2_000));
            assert!((acc.to_stats().p50_ms - us as f64 / 1e3).abs() / (us as f64 / 1e3) < 0.05);
        }
    }

    #[test]
    fn bottleneck_model_family_and_retired_wave_invariants() {
        use PipelineBottleneck as B;
        let (t0, end) = (Instant::now(), Instant::now() + Duration::from_secs(2));
        let check = |fps, flags: u8, n, f, sink: Option<SinkExportReport>, exp| {
            let mut tc = TelemetryCollector::new();
            tc.set_nominal_fps(fps);
            tc.set_realtime_deadline(flags & 1 != 0);
            tc.set_source_live(flags & 2 != 0);
            for i in 1..=n {
                tc.record_frame_at(ft_us(f), t0 + Duration::from_millis(i * 10));
            }
            let ret = sink.map(|s| (s, false)).into_iter().collect();
            assert_eq!(
                tc.build_export_report(end, ret, vec![], 2, None).bottleneck,
                exp
            );
        };
        let s1 = Some(exp_sink(32, 1.8, 0, 0.0, 448.0));
        let s2 = Some(exp_sink(64, 9.2, 50, 160.0, 0.0));
        let s3 = Some(exp_sink(64, 2.0, 0, 0.0, 0.0));
        check(
            60.0,
            2,
            32,
            [13_500, 2_000, 1_000, 0, 0, 0, 16_500],
            None,
            B::Paced,
        );
        check(
            60.0,
            1,
            32,
            [300, 2_000, 0, 0, 0, 14_000, 16_300],
            s1,
            B::Paced,
        );
        check(
            30.0,
            0,
            64,
            [2_500, 2_500, 2_500, 0, 2_500, 0, 10_000],
            s2,
            B::Sink,
        );
        check(
            30.0,
            0,
            16,
            [0, 2_000, 1_000, 8_000, 0, 0, 11_000],
            None,
            B::NativeSync,
        );
        check(
            30.0,
            1,
            64,
            [1_000, 8_000, 1_000, 0, 0, 0, 10_000],
            s3,
            B::Stitch,
        );

        // Single incidental stall in rolling + cumulative must NOT classify as Sink.
        let mut inc = TelemetryCollector::new();
        for i in 1..=256u64 {
            let sw = if i == 128 { 30_000 } else { 0 };
            let ft = ft_us([1_000, 6_000, 3_000, 0, sw, 0, 10_000 + sw]);
            inc.record_frame_at(ft, t0 + Duration::from_millis(i * 10));
        }
        let ls = mk_sink(
            "enc",
            SinkPolicyKind::Abort,
            SinkHealth::Healthy,
            8.0,
            true,
            0,
        );
        assert_eq!(inc.build_snapshot(end, vec![ls], 2).bottleneck, B::Stitch);
        let inc_s = vec![(exp_sink(256, 8.0, 1, 30.0, 0.0), false)];
        assert_eq!(
            inc.build_export_report(end, inc_s, vec![], 2, None)
                .bottleneck,
            B::Stitch
        );

        // Retired offline waves must never poison subsequent clean live or file-to-RTMP runs.
        let off = mk_sink(
            "off",
            SinkPolicyKind::Abort,
            SinkHealth::Finished,
            50.0,
            false,
            0,
        );
        for (is_live, off_stalls, f2) in [
            (true, 0, [28_000, 3_000, 0, 0, 0, 0, 31_000]),
            (false, 18, [0, 12_000, 0, 0, 0, 3_000, 15_000]),
        ] {
            let mut tc = TelemetryCollector::new();
            tc.set_nominal_fps(30.0);
            let f1 = ft_us([0, 20_000, 0, 0, 5_000, 0, 50_000]);
            for i in 1..=20u64 {
                tc.record_frame_at(f1, t0 + Duration::from_millis(i * 50));
            }
            let ret_exp = exp_sink(20, 50.0, off_stalls, off_stalls as f64 * 5.0, 0.0);
            tc.retire_sink_wave([(off.clone(), ret_exp, false)]);
            tc.set_realtime_deadline(true);
            tc.set_source_live(is_live);
            for i in 1..=10u64 {
                tc.record_frame_at(ft_us(f2), t0 + Duration::from_millis(1000 + i * 20));
            }
            let live_exp = vec![(exp_sink(10, 4.0, 0, 0.0, 30.0), false)];
            let r = tc.build_export_report(end, live_exp, vec![], 2, None);
            assert!(r.health.status == SessionHealthStatus::Healthy && r.bottleneck != B::Sink);
            if is_live {
                assert_eq!(r.bottleneck, B::Paced);
            }
        }

        let families = [
            ("/models/yolo26n.onnx", "yolo26n"),
            ("/models/yolo26s_fp16.engine", "yolo26s"),
            ("C:\\Users\\coach\\yolo11n-640.onnx", "yolo11n"),
            ("/models/yolov11m.onnx", "yolo11m"),
            ("/home/secretuser/FC_SecretClub_yolo26s.onnx", "yolo26s"),
            ("/home/secretuser/club/custom_club_ball.onnx", "custom"),
        ];
        for (p, exp) in families {
            assert_eq!(classify_model_family(Path::new(p)), exp, "{p}");
        }
    }

    #[test]
    fn replay_stage_attribution_bottleneck_and_upstream_stats() {
        let t0 = Instant::now();

        // Inactive replay leaves replay.samples == 0 and omits replay from SessionSummary.
        let mut inactive = TelemetryCollector::new();
        inactive.set_gpu_name("Test GPU".into());
        inactive.record_frame_at(
            FrameTiming {
                stitch: Duration::from_millis(4),
                readback: Duration::from_millis(2),
                total: Duration::from_millis(7),
                output_delivered: true,
                ..Default::default()
            },
            t0 + Duration::from_millis(7),
        );
        let inactive_rep = inactive.export_report();
        assert_eq!(inactive_rep.stages.replay.samples, 0);
        assert!(inactive_rep.upstream.is_none());
        let inactive_snap = inactive.snapshot();
        assert_eq!(inactive_snap.avg_replay_ms, 0.0);
        let inactive_summary = format!(
            "{}",
            SessionSummary {
                snapshot: inactive_snap
            }
        );
        assert!(!inactive_summary.contains("replay="), "{inactive_summary}");

        // Active replay subtracts cleanly from unattributed (no double-counting) and
        // classifies as PipelineBottleneck::Replay when dominant.
        let mut active = TelemetryCollector::new();
        active.set_gpu_name("Test GPU".into());
        for i in 1..=16u64 {
            active.record_frame_at(
                FrameTiming {
                    source_wait: Duration::from_millis(1),
                    stitch: Duration::from_millis(2),
                    readback: Duration::from_millis(1),
                    replay: Duration::from_millis(10),
                    total: Duration::from_millis(15),
                    output_delivered: true,
                    ..Default::default()
                },
                t0 + Duration::from_millis(i * 15),
            );
        }
        let stats = UpstreamDecodeStats {
            frames_decoded: 32,
            decode_ms: 48.0,
            hw_transfer_ms: 16.0,
            convert_ms: 8.0,
        };
        active.record_upstream_stats(stats);
        active.record_upstream_stats(UpstreamDecodeStats::default());
        let rep = active.export_report();
        assert_eq!(rep.stages.replay.samples, 16);
        assert!((rep.stages.replay.mean_ms - 10.0).abs() < 0.01);
        assert!((rep.stages.unattributed.mean_ms - 1.0).abs() < 0.01);
        assert_eq!(rep.bottleneck, PipelineBottleneck::Replay);
        assert_eq!(rep.upstream, Some(stats));
        assert!((stats.mean_decode_ms() - 1.5).abs() < 1e-9);
        assert!((stats.mean_hw_transfer_ms() - 0.5).abs() < 1e-9);
        assert!((stats.mean_convert_ms() - 0.25).abs() < 1e-9);
        let empty = UpstreamDecodeStats::default();
        assert_eq!(
            (
                empty.mean_decode_ms(),
                empty.mean_hw_transfer_ms(),
                empty.mean_convert_ms()
            ),
            (0.0, 0.0, 0.0)
        );

        let snap = active.snapshot();
        assert!((snap.avg_replay_ms - 10.0).abs() < 0.01);
        assert!((snap.avg_unattributed_ms - 1.0).abs() < 0.01);
        assert_eq!(snap.bottleneck, PipelineBottleneck::Replay);
        let summary = format!("{}", SessionSummary { snapshot: snap });
        assert!(
            summary.contains("Bottleneck:  replay") && summary.contains("replay=10.0"),
            "{summary}"
        );
    }
}
