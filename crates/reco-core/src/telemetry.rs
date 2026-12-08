//! Always-on telemetry for the parallel stitch pipeline.
//!
//! Collects non-overlapping pipeline-thread stage timings, capture freshness,
//! and detection statistics in fixed-size rings without heap allocation or GPU
//! synchronization in the frame loop.
//!
//! Sessions combine these measurements with per-sink worker statistics, fixed
//! structural pipeline delay, and sink health for polling and periodic
//! [`TelemetrySink`] delivery.

use std::time::{Duration, Instant};

/// Rolling sample window shared by pipeline and sink-worker averages.
pub(crate) const TELEMETRY_WINDOW: usize = 256;

/// Fixed-size rolling window of nanosecond durations (no heap allocation).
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

    pub(crate) fn avg_ms(&self) -> f32 {
        if self.len == 0 {
            return 0.0;
        }
        (self.sum_ns as f64 / self.len as f64 / 1e6) as f32
    }
}

/// Non-overlapping pipeline-thread timing attributed to one completed output frame.
///
/// Every stage field represents a disjoint segment on the pipeline thread, so
/// `source_wait + upload + detection + tracking + stitch + readback + submit + sink_wait <= total`.
/// Overlapped background work (decode threads, GPU execution between submissions,
/// and async sink workers) is measured separately rather than summed into `total`.
///
/// `None` means unmeasured; `Some(Duration::ZERO)` means measured zero or known skipped work.
/// Buffered lookahead frames retain producer-side work, excluding residence in the lookahead queue.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameTiming {
    /// Time the pipeline thread spent waiting in `FrameSource::next_frame`.
    pub source_wait: Option<Duration>,
    /// Native staging / pre-detection upload work on the pipeline thread.
    pub upload: Option<Duration>,
    /// Detection dispatch, including preprocessing, inference, and world mapping.
    pub detection: Option<Duration>,
    /// Observation expiry, trackers, panning, and coverage pose resolution.
    pub tracking: Option<Duration>,
    /// Render command encoding (GPU) or software stitching (CPU), excluding readback and delivery.
    pub stitch: Option<Duration>,
    /// GPU delivery submit + readback sync/copy (frame N-2, including waiting for
    /// queued asynchronous GPU render and color-conversion work), or CPU NV12 conversion.
    pub readback: Option<Duration>,
    /// Active synchronous sink delivery work (pooled memcpy + enqueue, or inline consume),
    /// excluding blocking backpressure waits on full threaded sink queues.
    pub submit: Option<Duration>,
    /// Time spent blocked waiting for space in full threaded sink queues (backpressure).
    pub sink_wait: Option<Duration>,
    /// Total attributed pipeline-thread time (excluding lookahead queue residence).
    pub total: Option<Duration>,
}

/// Primary throughput limiter observed in the recent rolling window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineBottleneck {
    /// Insufficient frames or timing data to identify a bottleneck.
    Unknown,
    /// Pipeline thread is primarily waiting on `FrameSource::next_frame` (decode or capture).
    Source,
    /// Output sink worker(s) are pacing the pipeline through backpressure.
    Sink,
    /// Active detection dispatch dominates pipeline-thread time.
    Detection,
    /// Active tracking, panning, and coverage resolution dominate pipeline-thread time.
    Tracking,
    /// Native staging / upload dominates pipeline-thread time.
    Upload,
    /// Render command encoding (GPU) or software stitching (CPU) dominates pipeline-thread time.
    Stitch,
    /// GPU conversion / completion sync / readback (or CPU NV12 conversion) dominates.
    Readback,
    /// Active synchronous sink copy or inline sink delivery dominates.
    Submit,
    /// No single stage dominates pipeline-thread time.
    Balanced,
}

impl std::fmt::Display for PipelineBottleneck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let label = match self {
            Self::Unknown => "unknown",
            Self::Source => "source",
            Self::Sink => "sink",
            Self::Detection => "detection",
            Self::Tracking => "tracking",
            Self::Upload => "upload",
            Self::Stitch => "stitch",
            Self::Readback => "readback",
            Self::Submit => "submit",
            Self::Balanced => "balanced",
        };
        f.write_str(label)
    }
}

/// Delivery mode of an attached output sink, mirrored for serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SinkDeliveryKind {
    /// Dedicated worker thread behind a bounded queue.
    Threaded,
    /// Synchronous delivery on the pipeline thread.
    Inline,
}

/// Error policy of an attached output sink, mirrored for serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SinkPolicyKind {
    /// Failure aborts the session (primary recording sink).
    Abort,
    /// Failure detaches only this sink while remaining sinks continue (optional / lossy sink).
    Detach,
}

/// Operational health of an individual output sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SinkHealth {
    /// Active and lossless without drops or failure (including normal backpressure pacing).
    Healthy,
    /// Active, but experiencing frame drops.
    Degraded,
    /// Finalized cleanly after draining submitted frames.
    Finished,
    /// Optional (`Detach`) sink failed and was detached while the session continued.
    Detached,
    /// Critical (`Abort`) sink failed.
    Failed,
}

impl std::fmt::Display for SinkHealth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let label = match self {
            Self::Healthy => "healthy",
            Self::Degraded => "degraded",
            Self::Finished => "finished",
            Self::Detached => "detached",
            Self::Failed => "failed",
        };
        f.write_str(label)
    }
}

/// Per-sink telemetry and health snapshot.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SinkTelemetry {
    /// Human-readable sink name (from `OutputSink::name`).
    pub name: String,
    /// Threaded vs inline delivery mode.
    pub delivery: SinkDeliveryKind,
    /// Abort (primary recording) vs Detach (optional / lossy) error policy.
    pub error_policy: SinkPolicyKind,
    /// Current sink health status.
    pub health: SinkHealth,
    /// Frames submitted to this sink by the session.
    pub frames_submitted: u64,
    /// Frames consumed by this sink.
    pub frames_consumed: u64,
    /// Cumulative frames dropped internally by this sink.
    pub frames_dropped: u64,
    /// Frames currently queued or in flight in a threaded sink (`0` for inline/finished sinks).
    pub queue_depth: usize,
    /// Configured bounded channel capacity (`0` for inline sinks).
    pub queue_capacity: usize,
    /// Recent-window mean `OutputSink::consume` duration on this sink (ms).
    /// For threaded sinks this runs overlapped on the sink worker thread.
    pub avg_consume_ms: f32,
    /// Total times `submit` blocked on a full bounded queue.
    pub backpressure_stalls: u64,
    /// Cumulative time `submit` spent blocked on backpressure for this sink (ms).
    pub backpressure_ms: f32,
    /// Whether this sink caused a backpressure stall within the rolling telemetry window.
    pub backpressure_recent: bool,
    /// Failure message if this sink failed or was detached.
    pub last_error: Option<String>,
}

/// Overall session health classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionHealthStatus {
    /// All sinks are healthy/finished and no frames were dropped.
    Healthy,
    /// At least one sink is degraded, dropped frames, or detached while primary recording stayed intact.
    Degraded,
    /// A critical (`Abort`) sink failed.
    Failed,
}

impl std::fmt::Display for SessionHealthStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let label = match self {
            Self::Healthy => "healthy",
            Self::Degraded => "degraded",
            Self::Failed => "failed",
        };
        f.write_str(label)
    }
}

/// Aggregated session health, drop/freshness counters, and recording isolation signal.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SessionHealth {
    /// Overall session health status.
    pub status: SessionHealthStatus,
    /// `true` when no primary (`Abort`-policy) sink has failed or dropped frames,
    /// even if optional (`Detach`-policy) sinks failed, detached, or dropped frames.
    pub recording_unaffected: bool,
    /// Total frames dropped across all active, detached, and finished sinks.
    pub sink_frames_dropped: u64,
    /// Buffered lookahead frames discarded on cancellation or frame-limit stop.
    pub lookahead_frames_discarded: u64,
    /// Output frames whose source `CaptureTiming` repeated at least one camera's previous timestamp.
    pub repeated_source_frames: u64,
    /// Latest observed maximum per-camera capture age (ms), when `CaptureTiming` is supplied.
    pub latest_capture_age_ms: Option<f32>,
    /// Mean maximum per-camera capture age over the recent window (ms), when supplied.
    pub avg_capture_age_ms: Option<f32>,
}

#[derive(Clone, Copy, Default)]
struct FrameSample {
    timing: FrameTiming,
    completed_at: Option<Instant>,
    capture_age_ms: Option<f32>,
}

/// Fixed-size ring buffer. No heap allocation.
struct RingBuffer<const N: usize> {
    buf: [FrameSample; N],
    head: usize,
    len: usize,
}

impl<const N: usize> RingBuffer<N> {
    fn new() -> Self {
        Self {
            buf: [FrameSample::default(); N],
            head: 0,
            len: 0,
        }
    }

    fn push(&mut self, timing: FrameTiming, completed_at: Instant, capture_age_ms: Option<f32>) {
        self.buf[self.head] = FrameSample {
            timing,
            completed_at: Some(completed_at),
            capture_age_ms,
        };
        self.head = (self.head + 1) % N;
        if self.len < N {
            self.len += 1;
        }
    }

    fn iter(&self) -> impl Iterator<Item = &FrameSample> {
        let start = if self.len < N { 0 } else { self.head };
        (0..self.len).map(move |i| &self.buf[(start + i) % N])
    }

    fn recent_fps(&self) -> Option<f32> {
        if self.len < 2 {
            return None;
        }
        let first = if self.len < N { 0 } else { self.head };
        let last = (self.head + N - 1) % N;
        let elapsed = self.buf[last]
            .completed_at?
            .duration_since(self.buf[first].completed_at?);
        (elapsed > Duration::ZERO).then(|| (self.len - 1) as f32 / elapsed.as_secs_f32())
    }
}

/// Always-on telemetry accumulator.
///
/// Call [`record_frame`](Self::record_frame) once per completed output frame.
/// Call [`snapshot`](Self::snapshot) (or [`StitchSession::telemetry_snapshot`](crate::session::StitchSession::telemetry_snapshot))
/// for a point-in-time read-only view.
pub struct TelemetryCollector {
    frame_count: u64,
    ring: RingBuffer<TELEMETRY_WINDOW>,
    total_detections: u64,
    ball_present_frames: u64,
    active_tracks: u32,
    max_frame_time: Duration,
    session_start: Option<Instant>,
    nominal_fps: Option<f64>,
    lookahead_frames_discarded: u64,
    repeated_source_frames: u64,
    latest_capture_age_ms: Option<f32>,
    gpu_name: String,
    encoder_name: Option<String>,
    decode_mode: Option<String>,
}

impl TelemetryCollector {
    /// Create an empty telemetry collector.
    pub fn new() -> Self {
        Self {
            frame_count: 0,
            ring: RingBuffer::new(),
            total_detections: 0,
            ball_present_frames: 0,
            active_tracks: 0,
            max_frame_time: Duration::ZERO,
            session_start: None,
            nominal_fps: None,
            lookahead_frames_discarded: 0,
            repeated_source_frames: 0,
            latest_capture_age_ms: None,
            gpu_name: String::new(),
            encoder_name: None,
            decode_mode: None,
        }
    }

    /// Record the active GPU or software backend label.
    pub fn set_gpu_name(&mut self, name: String) {
        self.gpu_name = name;
    }

    /// Record the active encoder name.
    pub fn set_encoder_name(&mut self, name: String) {
        self.encoder_name = Some(name);
    }

    /// Record the active decode mode label.
    pub fn set_decode_mode(&mut self, mode: String) {
        self.decode_mode = Some(mode);
    }

    /// Set the nominal source/output frame rate used to convert fixed structural
    /// pipeline delay from frames to milliseconds. Non-finite or non-positive values are ignored.
    pub fn set_nominal_fps(&mut self, fps: f64) {
        if fps.is_finite() && fps > 0.0 {
            self.nominal_fps = Some(fps);
        }
    }

    /// Anchor session wall time before reading the first source frame.
    /// Subsequent runs retain the original origin and cumulative counters.
    pub(crate) fn start(&mut self) {
        self.session_start.get_or_insert_with(Instant::now);
    }

    /// Record timing for one completed output frame.
    pub fn record_frame(&mut self, timing: FrameTiming) {
        self.record_frame_at(timing, Instant::now(), None, false);
    }

    pub(crate) fn record_frame_with_freshness(
        &mut self,
        timing: FrameTiming,
        capture_age_ms: Option<f32>,
        repeated_source: bool,
    ) {
        self.record_frame_at(timing, Instant::now(), capture_age_ms, repeated_source);
    }

    fn record_frame_at(
        &mut self,
        timing: FrameTiming,
        completed_at: Instant,
        capture_age_ms: Option<f32>,
        repeated_source: bool,
    ) {
        self.session_start.get_or_insert(completed_at);
        self.frame_count += 1;
        if let Some(total) = timing.total
            && total > self.max_frame_time
        {
            self.max_frame_time = total;
        }
        if repeated_source {
            self.repeated_source_frames += 1;
        }
        if let Some(age) = capture_age_ms {
            self.latest_capture_age_ms = Some(age);
        }
        self.ring.push(timing, completed_at, capture_age_ms);
    }

    pub(crate) fn record_lookahead_discarded(&mut self, count: u64) {
        self.lookahead_frames_discarded += count;
    }

    /// Record mapped detection and tracking observation counts for one output frame.
    pub fn record_detections(&mut self, count: u32, active_tracks: u32, ball_present: bool) {
        self.total_detections += count as u64;
        self.active_tracks = active_tracks;
        if ball_present {
            self.ball_present_frames += 1;
        }
    }

    /// Build a standalone point-in-time snapshot (no sink telemetry or structural delay).
    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.build_snapshot(Instant::now(), Vec::new(), 0)
    }

    /// Build a full session snapshot combining pipeline timings, per-sink telemetry,
    /// structural delay, bottleneck classification, and session health.
    pub(crate) fn snapshot_for_session(
        &self,
        sinks: Vec<SinkTelemetry>,
        pipeline_delay_frames: u32,
    ) -> TelemetrySnapshot {
        self.build_snapshot(Instant::now(), sinks, pipeline_delay_frames)
    }

    fn build_snapshot(
        &self,
        now: Instant,
        sinks: Vec<SinkTelemetry>,
        pipeline_delay_frames: u32,
    ) -> TelemetrySnapshot {
        let elapsed = self
            .session_start
            .map(|s| now.duration_since(s))
            .unwrap_or(Duration::ZERO);
        let fps_average = if elapsed.as_secs_f32() > 0.0 {
            self.frame_count as f32 / elapsed.as_secs_f32()
        } else {
            0.0
        };

        let avg = |extract: fn(&FrameTiming) -> Option<Duration>| -> f32 {
            let mut sum = 0.0_f64;
            let mut count = 0u32;
            for sample in self.ring.iter() {
                if let Some(d) = extract(&sample.timing) {
                    sum += d.as_secs_f64() * 1000.0;
                    count += 1;
                }
            }
            if count > 0 {
                (sum / f64::from(count)) as f32
            } else {
                0.0
            }
        };

        let window_len = self.ring.len as f64;
        let window_avg = |extract: fn(&FrameTiming) -> Option<Duration>| -> f32 {
            if self.ring.len == 0 {
                return 0.0;
            }
            let sum: f64 = self
                .ring
                .iter()
                .filter_map(|s| extract(&s.timing).map(|d| d.as_secs_f64() * 1000.0))
                .sum();
            (sum / window_len) as f32
        };

        let avg_source_wait_ms = avg(|t| t.source_wait);
        let avg_upload_ms = avg(|t| t.upload);
        let avg_detection_ms = avg(|t| t.detection);
        let avg_tracking_ms = avg(|t| t.tracking);
        let avg_stitch_ms = avg(|t| t.stitch);
        let avg_readback_ms = avg(|t| t.readback);
        let avg_submit_ms = avg(|t| t.submit);
        let avg_sink_wait_ms = avg(|t| t.sink_wait);

        // Per-window-frame stage shares guarantee that mixed measured/unmeasured
        // frames never cause `avg_host_work_ms` to exceed `avg_total_ms` or bias
        // bottleneck classification with a single sparse sample.
        let share_source_wait_ms = window_avg(|t| t.source_wait);
        let share_upload_ms = window_avg(|t| t.upload);
        let share_detection_ms = window_avg(|t| t.detection);
        let share_tracking_ms = window_avg(|t| t.tracking);
        let share_stitch_ms = window_avg(|t| t.stitch);
        let share_readback_ms = window_avg(|t| t.readback);
        let share_submit_ms = window_avg(|t| t.submit);
        let share_sink_wait_ms = window_avg(|t| t.sink_wait);
        let avg_host_work_ms = share_upload_ms
            + share_detection_ms
            + share_tracking_ms
            + share_stitch_ms
            + share_readback_ms
            + share_submit_ms;
        let avg_total_ms = avg(|t| t.total);
        let p99_total_ms = self.percentile_ms(|t| t.total, 0.99);

        let fps_recent = self.ring.recent_fps().unwrap_or(fps_average);
        let wall_frame_ms = if fps_recent > 0.0 {
            1000.0 / fps_recent
        } else {
            0.0
        };

        let pipeline_delay_ms = if pipeline_delay_frames == 0 {
            0.0
        } else if let Some(fps) = self.nominal_fps {
            (f64::from(pipeline_delay_frames) * 1000.0 / fps) as f32
        } else {
            0.0
        };

        let mut avg_active_encode_worker_ms = 0.0_f32;
        let mut avg_any_encode_worker_ms = 0.0_f32;
        let mut backpressure_stalls = 0u64;
        let mut backpressure_ms = 0.0_f32;
        let mut sink_frames_dropped = 0u64;
        let mut any_abort_failed = false;
        let mut any_abort_dropped = false;
        let mut any_degraded_or_detached = false;

        for sink in &sinks {
            if sink.delivery == SinkDeliveryKind::Threaded {
                avg_any_encode_worker_ms = avg_any_encode_worker_ms.max(sink.avg_consume_ms);
                if sink.health != SinkHealth::Detached {
                    avg_active_encode_worker_ms =
                        avg_active_encode_worker_ms.max(sink.avg_consume_ms);
                }
            }
            backpressure_stalls += sink.backpressure_stalls;
            backpressure_ms += sink.backpressure_ms;
            sink_frames_dropped += sink.frames_dropped;

            if sink.error_policy == SinkPolicyKind::Abort {
                if sink.health == SinkHealth::Failed {
                    any_abort_failed = true;
                }
                if sink.frames_dropped > 0 {
                    any_abort_dropped = true;
                }
            }
            if matches!(
                sink.health,
                SinkHealth::Degraded | SinkHealth::Detached | SinkHealth::Failed
            ) {
                any_degraded_or_detached = true;
            }
        }
        let avg_encode_worker_ms = if avg_active_encode_worker_ms > 0.0 {
            avg_active_encode_worker_ms
        } else {
            avg_any_encode_worker_ms
        };

        let avg_capture_age_ms = {
            let mut sum = 0.0_f64;
            let mut count = 0u32;
            for sample in self.ring.iter() {
                if let Some(age) = sample.capture_age_ms {
                    sum += f64::from(age);
                    count += 1;
                }
            }
            (count > 0).then(|| (sum / f64::from(count)) as f32)
        };

        let recording_unaffected = !any_abort_failed && !any_abort_dropped;
        let status = if any_abort_failed {
            SessionHealthStatus::Failed
        } else if any_degraded_or_detached || sink_frames_dropped > 0 {
            SessionHealthStatus::Degraded
        } else {
            SessionHealthStatus::Healthy
        };

        let health = SessionHealth {
            status,
            recording_unaffected,
            sink_frames_dropped,
            lookahead_frames_discarded: self.lookahead_frames_discarded,
            repeated_source_frames: self.repeated_source_frames,
            latest_capture_age_ms: self.latest_capture_age_ms,
            avg_capture_age_ms,
        };

        let bottleneck = classify_bottleneck(
            self.frame_count,
            [
                (PipelineBottleneck::Source, share_source_wait_ms),
                (PipelineBottleneck::Upload, share_upload_ms),
                (PipelineBottleneck::Detection, share_detection_ms),
                (PipelineBottleneck::Tracking, share_tracking_ms),
                (PipelineBottleneck::Stitch, share_stitch_ms),
                (PipelineBottleneck::Readback, share_readback_ms),
                (PipelineBottleneck::Submit, share_submit_ms),
                (PipelineBottleneck::Sink, share_sink_wait_ms),
            ],
            avg_total_ms,
            share_sink_wait_ms,
            &sinks,
        );

        let ball_pct = if self.frame_count > 0 {
            self.ball_present_frames as f32 / self.frame_count as f32 * 100.0
        } else {
            0.0
        };

        TelemetrySnapshot {
            frames_processed: self.frame_count,
            elapsed,
            fps_average,
            fps_recent,
            wall_frame_ms,
            pipeline_delay_frames,
            pipeline_delay_ms,
            bottleneck,
            avg_source_wait_ms,
            avg_upload_ms,
            avg_detection_ms,
            avg_tracking_ms,
            avg_stitch_ms,
            avg_readback_ms,
            avg_submit_ms,
            avg_sink_wait_ms,
            avg_host_work_ms,
            avg_total_ms,
            p99_total_ms,
            max_frame_ms: self.max_frame_time.as_secs_f32() * 1000.0,
            avg_encode_worker_ms,
            backpressure_stalls,
            backpressure_ms,
            sinks,
            health,
            total_detections: self.total_detections,
            detections_per_frame: if self.frame_count > 0 {
                self.total_detections as f32 / self.frame_count as f32
            } else {
                0.0
            },
            ball_presence_pct: ball_pct,
            active_tracks: self.active_tracks,
            gpu_name: self.gpu_name.clone(),
            encoder_name: self.encoder_name.clone(),
            decode_mode: self.decode_mode.clone(),
        }
    }

    fn percentile_ms(&self, extract: fn(&FrameTiming) -> Option<Duration>, pct: f32) -> f32 {
        let mut values: Vec<f32> = self
            .ring
            .iter()
            .filter_map(|s| extract(&s.timing).map(|d| d.as_secs_f32() * 1000.0))
            .collect();
        if values.is_empty() {
            return 0.0;
        }
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((values.len() as f32 * pct) as usize).min(values.len() - 1);
        values[idx]
    }
}

impl Default for TelemetryCollector {
    fn default() -> Self {
        Self::new()
    }
}

/// Deterministic parallel-pipeline bottleneck classifier.
///
/// Uses the non-overlapping pipeline-thread segments together with overlapped
/// threaded-sink worker timing and backpressure evidence. A stage must account
/// for at least 40% of the frame budget to be named the primary bottleneck;
/// otherwise the pipeline is classified as [`PipelineBottleneck::Balanced`].
fn classify_bottleneck(
    frames_processed: u64,
    stages: [(PipelineBottleneck, f32); 8],
    avg_total_ms: f32,
    share_sink_wait_ms: f32,
    sinks: &[SinkTelemetry],
) -> PipelineBottleneck {
    const DOMINANCE_THRESHOLD: f32 = 0.40;
    if frames_processed == 0 {
        return PipelineBottleneck::Unknown;
    }
    let stage_sum: f32 = stages.iter().map(|(_, ms)| *ms).sum();
    let denom = if avg_total_ms > 0.0 {
        avg_total_ms
    } else {
        stage_sum
    };
    if denom <= 0.0 {
        return PipelineBottleneck::Unknown;
    }

    // Overlapped sink workers run in parallel with the pipeline thread. When a
    // single non-detached threaded worker takes >= 90% of the pipeline period
    // AND has stalled the pipeline in the current window, that sink is pacing
    // throughput. Evaluate both conditions on the same sink so an unrelated,
    // detached, or long-past stalled sink cannot combine with another sink's stall.
    let single_sink_pacing = share_sink_wait_ms > 0.0
        && sinks.iter().any(|s| {
            s.delivery == SinkDeliveryKind::Threaded
                && matches!(
                    s.health,
                    SinkHealth::Healthy | SinkHealth::Degraded | SinkHealth::Finished
                )
                && s.backpressure_recent
                && s.avg_consume_ms >= denom * 0.90
        });
    if share_sink_wait_ms / denom >= DOMINANCE_THRESHOLD || single_sink_pacing {
        return PipelineBottleneck::Sink;
    }

    let (best_stage, best_ms) = stages.into_iter().fold(
        (PipelineBottleneck::Unknown, 0.0_f32),
        |(best_s, best_v), (s, v)| {
            if v > best_v { (s, v) } else { (best_s, best_v) }
        },
    );

    if best_ms / denom >= DOMINANCE_THRESHOLD {
        best_stage
    } else {
        PipelineBottleneck::Balanced
    }
}

/// Point-in-time telemetry snapshot.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TelemetrySnapshot {
    /// Total completed output frames processed by the session.
    pub frames_processed: u64,
    /// Wall time since the first run or recorded frame started, including prefill.
    #[serde(with = "duration_secs")]
    pub elapsed: Duration,
    /// Submitted frames divided by session wall time.
    pub fps_average: f32,
    /// Steady-state completion cadence over the recent rolling window.
    pub fps_recent: f32,
    /// Recent wall-clock interval per output frame (`1000.0 / fps_recent`, or `0.0`).
    pub wall_frame_ms: f32,
    /// Fixed structural pipeline delay in frames (`lookahead_frames + delivery_ring_frames`).
    pub pipeline_delay_frames: u32,
    /// Fixed structural pipeline delay in milliseconds at the nominal source frame rate.
    pub pipeline_delay_ms: f32,
    /// Primary throughput limiter in the recent rolling window.
    pub bottleneck: PipelineBottleneck,
    /// Mean pipeline-thread wait in `FrameSource::next_frame` (ms).
    pub avg_source_wait_ms: f32,
    /// Mean native staging / pre-detection upload work (ms).
    pub avg_upload_ms: f32,
    /// Mean detection-dispatch time per measured output frame, including known skipped ticks (ms).
    pub avg_detection_ms: f32,
    /// Mean expiry, tracker, panner, and coverage resolution time (ms).
    pub avg_tracking_ms: f32,
    /// Mean render command encoding (GPU) or software stitching (CPU) time (ms).
    pub avg_stitch_ms: f32,
    /// Mean GPU conversion/sync/readback time or CPU NV12 conversion time (ms).
    pub avg_readback_ms: f32,
    /// Mean active synchronous delivery work (excluding backpressure waits) (ms).
    pub avg_submit_ms: f32,
    /// Mean backpressure wait blocked on full threaded sink queues per frame (ms).
    pub avg_sink_wait_ms: f32,
    /// Mean active pipeline-thread work (`upload + detection + tracking + stitch + readback + submit`) (ms).
    pub avg_host_work_ms: f32,
    /// Mean total attributed pipeline-thread time per frame (ms).
    pub avg_total_ms: f32,
    /// 99th-percentile attributed pipeline-thread time in the recent window (ms).
    pub p99_total_ms: f32,
    /// Maximum attributed pipeline-thread time observed in the session (ms).
    pub max_frame_ms: f32,
    /// Largest recent-window overlapped consume time among threaded output sinks (ms).
    pub avg_encode_worker_ms: f32,
    /// Total times `submit` blocked on any threaded sink's full output queue.
    pub backpressure_stalls: u64,
    /// Cumulative time spent blocked on sink backpressure across all sinks (ms).
    pub backpressure_ms: f32,
    /// Per-sink telemetry and health for active, detached, and finalized sinks.
    pub sinks: Vec<SinkTelemetry>,
    /// Aggregated session health, drop/freshness accounting, and recording isolation signal.
    pub health: SessionHealth,
    /// Sum of cached mapped observations visible to output frames.
    pub total_detections: u64,
    /// Mean mapped observations per processed frame.
    pub detections_per_frame: f32,
    /// Percentage of processed frames with an active (non-lost) ball track.
    pub ball_presence_pct: f32,
    /// Active player tracks on the most recent frame.
    pub active_tracks: u32,
    /// Active GPU or software renderer label.
    pub gpu_name: String,
    /// Active encoder label, if configured.
    pub encoder_name: Option<String>,
    /// Active decode mode label, if configured.
    pub decode_mode: Option<String>,
}

mod duration_secs {
    use serde::Serializer;
    use std::time::Duration;

    pub fn serialize<S: Serializer>(d: &Duration, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(d.as_secs_f64())
    }
}

/// End-of-session summary formatter.
pub struct SessionSummary {
    /// Snapshot to format.
    pub snapshot: TelemetrySnapshot,
}

impl std::fmt::Display for SessionSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = &self.snapshot;
        writeln!(f, "--- Session Summary ---")?;
        writeln!(f, "Frames:      {} processed", s.frames_processed)?;
        writeln!(f, "Duration:    {:.1}s", s.elapsed.as_secs_f64())?;
        writeln!(
            f,
            "FPS:         {:.1} avg, {:.1} recent ({:.1} ms/frame wall)",
            s.fps_average, s.fps_recent, s.wall_frame_ms
        )?;
        if s.pipeline_delay_frames > 0 || s.pipeline_delay_ms > 0.0 {
            writeln!(
                f,
                "Delay:       {:.1} ms ({} frames fixed)",
                s.pipeline_delay_ms, s.pipeline_delay_frames
            )?;
        }
        writeln!(f, "Bottleneck:  {}", s.bottleneck)?;
        writeln!(
            f,
            "Health:      {} (recording_unaffected={})",
            s.health.status, s.health.recording_unaffected
        )?;
        writeln!(f, "GPU:         {}", s.gpu_name)?;
        if let Some(enc) = &s.encoder_name {
            writeln!(f, "Encoder:     {enc}")?;
        }
        if let Some(dec) = &s.decode_mode {
            writeln!(f, "Decode:      {dec}")?;
        }
        writeln!(f)?;
        writeln!(f, "Pipeline thread per output frame (avg / p99):")?;
        writeln!(f, "  Source wait: {:.1} ms", s.avg_source_wait_ms)?;
        if s.avg_upload_ms > 0.05 {
            writeln!(f, "  Staging:     {:.1} ms", s.avg_upload_ms)?;
        }
        if s.avg_detection_ms > 0.0 {
            writeln!(f, "  Detection:   {:.1} ms", s.avg_detection_ms)?;
        }
        if s.avg_tracking_ms > 0.0 {
            writeln!(f, "  Tracking:    {:.1} ms", s.avg_tracking_ms)?;
        }
        writeln!(f, "  Stitch:      {:.1} ms", s.avg_stitch_ms)?;
        writeln!(f, "  Readback:    {:.1} ms", s.avg_readback_ms)?;
        writeln!(f, "  Submit:      {:.1} ms", s.avg_submit_ms)?;
        if s.avg_sink_wait_ms > 0.0 || s.backpressure_stalls > 0 {
            writeln!(
                f,
                "  Sink wait:   {:.1} ms ({} stalls / {:.1} ms total)",
                s.avg_sink_wait_ms, s.backpressure_stalls, s.backpressure_ms
            )?;
        }
        writeln!(f, "  Host work:   {:.1} ms", s.avg_host_work_ms)?;
        writeln!(
            f,
            "  Total:       {:.1} / {:.1} ms",
            s.avg_total_ms, s.p99_total_ms
        )?;
        if !s.sinks.is_empty() {
            writeln!(f)?;
            writeln!(f, "Sinks:")?;
            for sink in &s.sinks {
                write!(
                    f,
                    "  {}: {} ({}/{} frames",
                    sink.name, sink.health, sink.frames_consumed, sink.frames_submitted
                )?;
                if sink.delivery == SinkDeliveryKind::Threaded {
                    write!(f, ", worker {:.1} ms overlapped", sink.avg_consume_ms)?;
                }
                if sink.frames_dropped > 0 {
                    write!(f, ", {} dropped", sink.frames_dropped)?;
                }
                if sink.backpressure_stalls > 0 {
                    write!(
                        f,
                        ", {} stalls/{:.1} ms",
                        sink.backpressure_stalls, sink.backpressure_ms
                    )?;
                }
                write!(f, ")")?;
                if let Some(err) = &sink.last_error {
                    write!(f, " - {err}")?;
                }
                writeln!(f)?;
            }
        } else if s.avg_encode_worker_ms > 0.0 || s.backpressure_stalls > 0 {
            writeln!(
                f,
                "  Output:      {:.1} ms (worker, overlapped); backpressure {} stalls / {:.1} ms",
                s.avg_encode_worker_ms, s.backpressure_stalls, s.backpressure_ms
            )?;
        }
        if s.health.sink_frames_dropped > 0
            || s.health.lookahead_frames_discarded > 0
            || s.health.repeated_source_frames > 0
            || s.health.avg_capture_age_ms.is_some()
        {
            writeln!(f)?;
            writeln!(f, "Drops & Freshness:")?;
            if s.health.sink_frames_dropped > 0 {
                writeln!(f, "  Sink dropped:      {}", s.health.sink_frames_dropped)?;
            }
            if s.health.lookahead_frames_discarded > 0 {
                writeln!(
                    f,
                    "  Lookahead discard: {}",
                    s.health.lookahead_frames_discarded
                )?;
            }
            if s.health.repeated_source_frames > 0 {
                writeln!(
                    f,
                    "  Repeated source:   {}",
                    s.health.repeated_source_frames
                )?;
            }
            if let Some(avg_age) = s.health.avg_capture_age_ms {
                let latest = s.health.latest_capture_age_ms.unwrap_or(avg_age);
                writeln!(
                    f,
                    "  Capture age:       {:.1} ms avg ({:.1} ms latest)",
                    avg_age, latest
                )?;
            }
        }
        if s.total_detections > 0 {
            writeln!(f)?;
            writeln!(f, "Detection:")?;
            writeln!(f, "  Ball present:  {:.0}% of frames", s.ball_presence_pct)?;
            writeln!(f, "  Detections:    {:.1}/frame", s.detections_per_frame)?;
        }
        Ok(())
    }
}

/// Receives periodic telemetry snapshots.
pub trait TelemetrySink: Send {
    /// Handle one telemetry snapshot emitted by a session.
    fn on_snapshot(&mut self, snapshot: &TelemetrySnapshot);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_pipeline_stages_never_exceed_total_and_separate_work_from_wait() {
        let mut tc = TelemetryCollector::new();
        tc.set_nominal_fps(30.0);
        for _ in 0..64 {
            tc.record_frame(FrameTiming {
                source_wait: Some(Duration::from_millis(2)),
                upload: Some(Duration::from_millis(1)),
                detection: Some(Duration::from_millis(4)),
                tracking: Some(Duration::from_millis(1)),
                stitch: Some(Duration::from_millis(2)),
                readback: Some(Duration::from_millis(2)),
                submit: Some(Duration::from_millis(1)),
                sink_wait: Some(Duration::from_millis(3)),
                total: Some(Duration::from_millis(16)),
            });
        }
        let snap = tc.snapshot();
        assert_eq!(snap.frames_processed, 64);
        assert!((snap.avg_host_work_ms - 11.0).abs() < 0.01);
        assert!((snap.avg_source_wait_ms - 2.0).abs() < 0.01);
        assert!((snap.avg_sink_wait_ms - 3.0).abs() < 0.01);
        assert!(
            snap.avg_host_work_ms + snap.avg_source_wait_ms + snap.avg_sink_wait_ms
                <= snap.avg_total_ms + 0.01
        );
        assert_eq!(snap.bottleneck, PipelineBottleneck::Balanced);
    }

    #[test]
    fn parallel_overlap_bottleneck_identifies_slow_sink_source_and_active_stage() {
        // Case 1: Overlapped sink worker (12 ms) paces a 10 ms pipeline -> 2 ms sink_wait, total 12 ms.
        let mut sink_bound = TelemetryCollector::new();
        for _ in 0..32 {
            sink_bound.record_frame(FrameTiming {
                source_wait: Some(Duration::ZERO),
                detection: Some(Duration::from_millis(8)),
                stitch: Some(Duration::from_millis(2)),
                sink_wait: Some(Duration::from_millis(2)),
                total: Some(Duration::from_millis(12)),
                ..Default::default()
            });
        }
        let slow_sink = SinkTelemetry {
            name: "x264".into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: SinkPolicyKind::Abort,
            health: SinkHealth::Healthy,
            frames_submitted: 32,
            frames_consumed: 30,
            frames_dropped: 0,
            queue_depth: 2,
            queue_capacity: 2,
            avg_consume_ms: 12.0,
            backpressure_stalls: 28,
            backpressure_ms: 56.0,
            backpressure_recent: true,
            last_error: None,
        };
        let snap = sink_bound.snapshot_for_session(vec![slow_sink], 0);
        assert_eq!(snap.bottleneck, PipelineBottleneck::Sink);
        // Lossless backpressure pacing does not mark a healthy export degraded.
        assert_eq!(snap.health.status, SessionHealthStatus::Healthy);
        assert!(snap.health.recording_unaffected);

        // Case 2: Fast overlapped sink (8 ms) behind 15 ms pipeline (13 ms detection) -> Detection.
        let mut det_bound = TelemetryCollector::new();
        for _ in 0..32 {
            det_bound.record_frame(FrameTiming {
                source_wait: Some(Duration::ZERO),
                detection: Some(Duration::from_millis(13)),
                stitch: Some(Duration::from_millis(2)),
                sink_wait: Some(Duration::ZERO),
                total: Some(Duration::from_millis(15)),
                ..Default::default()
            });
        }
        let fast_sink = SinkTelemetry {
            name: "nvenc".into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: SinkPolicyKind::Abort,
            health: SinkHealth::Healthy,
            frames_submitted: 32,
            frames_consumed: 32,
            frames_dropped: 0,
            queue_depth: 0,
            queue_capacity: 2,
            avg_consume_ms: 8.0,
            backpressure_stalls: 0,
            backpressure_ms: 0.0,
            backpressure_recent: false,
            last_error: None,
        };
        let snap = det_bound.snapshot_for_session(vec![fast_sink], 0);
        assert_eq!(snap.bottleneck, PipelineBottleneck::Detection);
        assert_eq!(snap.health.status, SessionHealthStatus::Healthy);

        // Case 3: Live 30fps source wait (28 ms) dominates 33 ms frame -> Source.
        let mut source_bound = TelemetryCollector::new();
        for _ in 0..16 {
            source_bound.record_frame(FrameTiming {
                source_wait: Some(Duration::from_millis(28)),
                stitch: Some(Duration::from_millis(3)),
                readback: Some(Duration::from_millis(1)),
                submit: Some(Duration::from_millis(1)),
                sink_wait: Some(Duration::ZERO),
                total: Some(Duration::from_millis(33)),
                ..Default::default()
            });
        }
        assert_eq!(
            source_bound.snapshot().bottleneck,
            PipelineBottleneck::Source
        );

        // Case 4: Unrelated detached slow sink must not combine with another sink's stall.
        let mut stitch_bound = TelemetryCollector::new();
        for _ in 0..16 {
            stitch_bound.record_frame(FrameTiming {
                stitch: Some(Duration::from_millis(14)),
                sink_wait: Some(Duration::from_micros(200)),
                total: Some(Duration::from_millis(15)),
                ..Default::default()
            });
        }
        let detached_slow = SinkTelemetry {
            name: "old-stream".into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: SinkPolicyKind::Detach,
            health: SinkHealth::Detached,
            frames_submitted: 4,
            frames_consumed: 2,
            frames_dropped: 2,
            queue_depth: 0,
            queue_capacity: 2,
            avg_consume_ms: 25.0,
            backpressure_stalls: 0,
            backpressure_ms: 0.0,
            backpressure_recent: false,
            last_error: Some("closed".into()),
        };
        let fast_with_stall = SinkTelemetry {
            name: "nvenc".into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: SinkPolicyKind::Abort,
            health: SinkHealth::Healthy,
            frames_submitted: 16,
            frames_consumed: 16,
            frames_dropped: 0,
            queue_depth: 0,
            queue_capacity: 2,
            avg_consume_ms: 2.0,
            backpressure_stalls: 1,
            backpressure_ms: 0.2,
            backpressure_recent: true,
            last_error: None,
        };
        let snap =
            stitch_bound.snapshot_for_session(vec![detached_slow, fast_with_stall.clone()], 0);
        assert_eq!(snap.bottleneck, PipelineBottleneck::Stitch);

        // Case 4b: Stale lifetime stall on a slow sink (backpressure_recent=false) must not
        // combine with another sink's current-window stall to trigger single_sink_pacing.
        let stale_slow = SinkTelemetry {
            name: "archive".into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: SinkPolicyKind::Abort,
            health: SinkHealth::Healthy,
            frames_submitted: 5000,
            frames_consumed: 5000,
            frames_dropped: 0,
            queue_depth: 0,
            queue_capacity: 2,
            avg_consume_ms: 14.0,
            backpressure_stalls: 1,
            backpressure_ms: 2.0,
            backpressure_recent: false,
            last_error: None,
        };
        let snap = stitch_bound.snapshot_for_session(vec![stale_slow, fast_with_stall], 0);
        assert_eq!(snap.bottleneck, PipelineBottleneck::Stitch);

        // Case 5: Mixed sparse/dense frames keep avg_host_work_ms <= avg_total_ms.
        let mut mixed = TelemetryCollector::new();
        mixed.record_frame(FrameTiming {
            detection: Some(Duration::from_millis(100)),
            total: Some(Duration::from_millis(100)),
            ..Default::default()
        });
        for _ in 0..9 {
            mixed.record_frame(FrameTiming {
                stitch: Some(Duration::from_millis(1)),
                total: Some(Duration::from_millis(1)),
                ..Default::default()
            });
        }
        let mixed_snap = mixed.snapshot();
        assert!(mixed_snap.avg_host_work_ms <= mixed_snap.avg_total_ms + 0.01);
    }

    #[test]
    fn pipeline_delay_ms_is_exact_for_nominal_fps_and_frame_depth() {
        let mut tc = TelemetryCollector::new();
        tc.set_nominal_fps(30.0);
        let snap = tc.snapshot_for_session(Vec::new(), 32);
        assert_eq!(snap.pipeline_delay_frames, 32);
        assert!((snap.pipeline_delay_ms - (32.0 * 1000.0 / 30.0)).abs() < 1e-3);

        tc.set_nominal_fps(60.0);
        let snap60 = tc.snapshot_for_session(Vec::new(), 32);
        assert!((snap60.pipeline_delay_ms - (32.0 * 1000.0 / 60.0)).abs() < 1e-3);

        let zero = tc.snapshot_for_session(Vec::new(), 0);
        assert_eq!(zero.pipeline_delay_ms, 0.0);
    }

    #[test]
    fn sparse_work_keeps_known_zero_distinct_from_unknown() {
        let mut tc = TelemetryCollector::new();
        for i in 0..256 {
            tc.record_frame(FrameTiming {
                detection: Some(Duration::from_millis(if i % 16 == 0 { 16 } else { 0 })),
                tracking: Some(Duration::from_millis(2)),
                upload: (i % 16 == 0).then_some(Duration::from_millis(8)),
                ..Default::default()
            });
        }
        let snap = tc.snapshot();
        assert_eq!(snap.avg_detection_ms, 1.0);
        assert_eq!(snap.avg_tracking_ms, 2.0);
        assert_eq!(snap.avg_upload_ms, 8.0);
    }

    #[test]
    fn throughput_uses_completion_cadence_including_ring_wrap() {
        let mut tc = TelemetryCollector::new();
        let start = Instant::now();
        tc.session_start = Some(start);
        for i in 1..=600 {
            tc.record_frame_at(
                FrameTiming {
                    total: Some(Duration::from_millis(1)),
                    ..Default::default()
                },
                start + Duration::from_millis(i * 10),
                None,
                false,
            );
        }
        let snap = tc.build_snapshot(start + Duration::from_secs(6), Vec::new(), 0);
        assert_eq!(snap.frames_processed, 600);
        assert_eq!(snap.fps_average, 100.0);
        assert_eq!(snap.fps_recent, 100.0);
        assert_eq!(snap.wall_frame_ms, 10.0);
        assert_eq!(snap.avg_total_ms, 1.0);
    }

    #[test]
    fn recording_unaffected_distinguishes_detach_failure_from_abort_failure() {
        let tc = TelemetryCollector::new();
        let healthy_rec = SinkTelemetry {
            name: "mp4".into(),
            delivery: SinkDeliveryKind::Threaded,
            error_policy: SinkPolicyKind::Abort,
            health: SinkHealth::Healthy,
            frames_submitted: 10,
            frames_consumed: 10,
            frames_dropped: 0,
            queue_depth: 0,
            queue_capacity: 2,
            avg_consume_ms: 2.0,
            backpressure_stalls: 0,
            backpressure_ms: 0.0,
            backpressure_recent: false,
            last_error: None,
        };
        let detached_stream = SinkTelemetry {
            name: "snapshot".into(),
            delivery: SinkDeliveryKind::Inline,
            error_policy: SinkPolicyKind::Detach,
            health: SinkHealth::Detached,
            frames_submitted: 5,
            frames_consumed: 4,
            frames_dropped: 1,
            queue_depth: 0,
            queue_capacity: 0,
            avg_consume_ms: 0.5,
            backpressure_stalls: 0,
            backpressure_ms: 0.0,
            backpressure_recent: false,
            last_error: Some("disk full".into()),
        };

        let degraded = tc.snapshot_for_session(vec![healthy_rec.clone(), detached_stream], 0);
        assert_eq!(degraded.health.status, SessionHealthStatus::Degraded);
        assert!(degraded.health.recording_unaffected);
        assert_eq!(degraded.health.sink_frames_dropped, 1);

        let mut failed_rec = healthy_rec;
        failed_rec.health = SinkHealth::Failed;
        failed_rec.last_error = Some("encoder error".into());
        let failed = tc.snapshot_for_session(vec![failed_rec], 0);
        assert_eq!(failed.health.status, SessionHealthStatus::Failed);
        assert!(!failed.health.recording_unaffected);
    }

    #[test]
    fn snapshot_serializes_cleanly_to_json_and_formats_summary() {
        let mut tc = TelemetryCollector::new();
        tc.set_gpu_name("Test GPU".into());
        tc.set_nominal_fps(30.0);
        for _ in 0..10 {
            tc.record_frame(FrameTiming {
                source_wait: Some(Duration::from_millis(2)),
                stitch: Some(Duration::from_millis(2)),
                total: Some(Duration::from_millis(5)),
                ..Default::default()
            });
        }
        let snapshot = tc.snapshot_for_session(Vec::new(), 2);
        let json = serde_json::to_value(&snapshot).expect("serialize snapshot");
        assert_eq!(json["pipeline_delay_frames"], 2);
        assert_eq!(json["health"]["recording_unaffected"], true);
        assert_eq!(json["health"]["status"], "healthy");

        let text = format!("{}", SessionSummary { snapshot });
        assert!(text.contains("Session Summary"));
        assert!(text.contains("Test GPU"));
        assert!(text.contains("Delay:"));
        assert!(text.contains("Bottleneck:"));
        assert!(text.contains("recording_unaffected=true"));
    }
}
