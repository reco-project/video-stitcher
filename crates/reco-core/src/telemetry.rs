//! Always-on rolling telemetry for the stitch pipeline.

use std::fmt;
use std::time::{Duration, Instant};

pub(crate) const TELEMETRY_WINDOW: usize = 256;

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
    pub(crate) tracking: Duration,
    pub(crate) stitch: Duration,
    pub(crate) readback: Duration,
    pub(crate) submit: Duration,
    pub(crate) sink_wait: Duration,
    pub(crate) pacing_wait: Duration,
    pub(crate) total: Duration,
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

/// Primary throughput limiter in the recent rolling window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineBottleneck {
    /// Insufficient timing data.
    Unknown,
    /// Waiting on `FrameSource::next_frame`.
    Source,
    /// Output sink worker backpressure.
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
    /// Active synchronous sink delivery work.
    Submit,
    /// No single stage dominates.
    Balanced,
}

display_enum!(PipelineBottleneck {
    Unknown => "unknown", Source => "source", Sink => "sink", Detection => "detection",
    Tracking => "tracking", Upload => "upload", Stitch => "stitch", Readback => "readback",
    Submit => "submit", Balanced => "balanced",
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
    /// Frames currently in flight (`0` for inline/finished sinks).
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

/// Always-on rolling telemetry accumulator.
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

    pub(crate) fn accumulate_retired_sink(&mut self, sink: &SinkTelemetry) {
        self.cleared_backpressure_stalls = self
            .cleared_backpressure_stalls
            .saturating_add(sink.backpressure_stalls);
        self.cleared_backpressure_ms += f64::from(sink.backpressure_ms);
        self.cleared_sink_frames_dropped = self
            .cleared_sink_frames_dropped
            .saturating_add(sink.frames_dropped);
        if sink.error_policy == SinkPolicyKind::Abort {
            self.cleared_abort_failed |= sink.health == SinkHealth::Failed;
            self.cleared_abort_dropped |= sink.frames_dropped > 0;
        }
    }

    fn effective_realtime_deadline(&self) -> bool {
        self.explicit_realtime_deadline || self.source_live
    }

    pub(crate) fn start(&mut self) {
        self.session_start.get_or_insert_with(Instant::now);
    }

    pub(crate) fn record_frame(&mut self, timing: FrameTiming) {
        self.record_frame_at(timing, Instant::now());
    }

    fn record_frame_at(&mut self, timing: FrameTiming, at: Instant) {
        self.session_start.get_or_insert(at);
        self.frame_count += 1;
        let recorded_period = self.nominal_period;
        let missed_deadline =
            recorded_period.is_some_and(|period| frame_missed_deadline(timing, period));
        if missed_deadline {
            self.deadline_misses += 1;
        }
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

    /// Build a standalone point-in-time snapshot (no sinks or pipeline delay).
    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.build_snapshot(Instant::now(), Vec::new(), 0)
    }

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
        let (mut sums, mut totals) = ([0.0_f64; 8], Vec::with_capacity(self.ring_len));
        let mut eff_total_sum_ms = 0.0_f64;
        let mut recent_deadline_misses = 0u32;
        let mut cadence_ratio_sum = 0.0_f64;
        let mut cadence_samples = 0u32;
        let mut single_source_stall = false;
        for i in 0..self.ring_len {
            let rec = self.ring[(start + i) % TELEMETRY_WINDOW];
            let t = rec.timing;
            if rec.missed_deadline {
                recent_deadline_misses += 1;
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
                t.submit,
                t.sink_wait,
            ];
            for (s, d) in sums.iter_mut().zip(stages) {
                *s += d.as_secs_f64() * 1000.0;
            }
            totals.push((t.total.as_secs_f64() * 1000.0) as f32);
        }
        let n = self.ring_len.max(1) as f64;
        let avgs = std::array::from_fn::<f32, 8, _>(|i| (sums[i] / n) as f32);
        let avg_total_ms = totals.iter().sum::<f32>() / totals.len().max(1) as f32;
        let eff_avg_total_ms = (eff_total_sum_ms / n) as f32;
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
        let mut bp_ms_total = self.cleared_backpressure_ms;
        let mut bp_stalls = self.cleared_backpressure_stalls;
        let mut lifetime_dropped = self.cleared_sink_frames_dropped;
        let mut lifetime_abort_failed = self.cleared_abort_failed;
        let mut lifetime_abort_dropped = self.cleared_abort_dropped;
        let (mut current_dropped, mut current_abort_failed, mut any_issue) = (0u64, false, false);
        for s in &sinks {
            if s.delivery == SinkDeliveryKind::Threaded {
                any_enc = any_enc.max(s.avg_consume_ms);
                if s.health != SinkHealth::Detached {
                    active_enc = active_enc.max(s.avg_consume_ms);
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
        let status = if current_abort_failed {
            SessionHealthStatus::Failed
        } else if any_issue || current_dropped > 0 || realtime_over_budget {
            SessionHealthStatus::Degraded
        } else {
            SessionHealthStatus::Healthy
        };
        let inv = if self.frame_count > 0 {
            1.0 / self.frame_count as f32
        } else {
            0.0
        };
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
            bottleneck: classify_bottleneck(
                self.ring_len as u64,
                avgs,
                eff_avg_total_ms,
                &sinks,
                active_over_budget,
                encode_over_budget,
                source_cadence_loss,
            ),
            avg_source_wait_ms: avgs[0],
            avg_upload_ms: avgs[1],
            avg_detection_ms: avgs[2],
            avg_tracking_ms: avgs[3],
            avg_stitch_ms: avgs[4],
            avg_readback_ms: avgs[5],
            avg_submit_ms: avgs[6],
            avg_sink_wait_ms: avgs[7],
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

fn classify_bottleneck(
    window_frames: u64,
    avgs: [f32; 8],
    avg_total_ms: f32,
    sinks: &[SinkTelemetry],
    active_over_budget: bool,
    encode_over_budget: bool,
    source_cadence_loss: bool,
) -> PipelineBottleneck {
    use PipelineBottleneck as B;
    const KINDS: [B; 8] = [
        B::Source,
        B::Upload,
        B::Detection,
        B::Tracking,
        B::Stitch,
        B::Readback,
        B::Submit,
        B::Sink,
    ];
    let denom = if avg_total_ms > 0.0 {
        avg_total_ms
    } else {
        avgs.iter().sum()
    };
    if window_frames == 0 || denom <= 0.0 {
        return B::Unknown;
    }
    if encode_over_budget {
        return B::Sink;
    }
    let sink_paced = avgs[7] > 0.0
        && sinks.iter().any(|s| {
            s.delivery == SinkDeliveryKind::Threaded
                && !matches!(s.health, SinkHealth::Detached | SinkHealth::Failed)
                && s.backpressure_recent
                && s.avg_consume_ms >= denom * 0.90
        });
    if active_over_budget {
        // Active processing missed frame-period deadlines: surface the largest active
        // processing limiter before the general 40% dominance check so live arrival
        // waits (source_wait) do not mask the real culprit. Deliberate pacing wait is
        // already excluded from `sink_wait`, so unpaced sink backpressure stays visible.
        let (best_work, work_ms) = KINDS[1..]
            .iter()
            .copied()
            .zip(avgs[1..].iter().copied())
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if work_ms > 0.0 {
            return best_work;
        }
    }
    if avgs[7] / denom >= 0.40 || sink_paced {
        return B::Sink;
    }
    let (best, ms) = KINDS
        .into_iter()
        .zip(avgs)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    if ms / denom >= 0.40 {
        return best;
    }
    if source_cadence_loss && ms > 0.0 {
        return best;
    }
    B::Balanced
}

/// Point-in-time telemetry snapshot.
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
    /// Mean GPU readback / conversion or CPU NV12 time (ms).
    pub avg_readback_ms: f32,
    /// Mean active synchronous sink delivery work (ms).
    pub avg_submit_ms: f32,
    /// Mean blocking backpressure wait on full sink queues (ms).
    pub avg_sink_wait_ms: f32,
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
        writeln!(
            f,
            "Stages (ms): src={:.1} up={:.1} det={:.1} trk={:.1} stitch={:.1} rb={:.1} sub={:.1} wait={:.1} | total={:.1} p99={:.1}",
            s.avg_source_wait_ms,
            s.avg_upload_ms,
            s.avg_detection_ms,
            s.avg_tracking_ms,
            s.avg_stitch_ms,
            s.avg_readback_ms,
            s.avg_submit_ms,
            s.avg_sink_wait_ms,
            s.avg_total_ms,
            s.p99_total_ms,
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
}
