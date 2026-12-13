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
    /// All sinks healthy/finished and zero dropped frames.
    Healthy,
    /// At least one sink degraded, dropped frames, or detached.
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
}

/// Always-on rolling telemetry accumulator.
pub struct TelemetryCollector {
    frame_count: u64,
    ring: [(FrameTiming, Option<Instant>); TELEMETRY_WINDOW],
    ring_head: usize,
    ring_len: usize,
    total_detections: u64,
    ball_present_frames: u64,
    active_tracks: u32,
    session_start: Option<Instant>,
    nominal_fps: Option<f64>,
    gpu_name: String,
    encoder_name: Option<String>,
    decode_mode: Option<String>,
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
            ring: [(FrameTiming::default(), None); TELEMETRY_WINDOW],
            ring_head: 0,
            ring_len: 0,
            total_detections: 0,
            ball_present_frames: 0,
            active_tracks: 0,
            session_start: None,
            nominal_fps: None,
            gpu_name: String::new(),
            encoder_name: None,
            decode_mode: None,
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

    /// Set the nominal frame rate used to convert fixed pipeline delay to ms.
    pub fn set_nominal_fps(&mut self, fps: f64) {
        if fps.is_finite() && fps > 0.0 {
            self.nominal_fps = Some(fps);
        }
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
        self.ring[self.ring_head] = (timing, Some(at));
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
            .then(|| self.ring[last].1.zip(self.ring[start].1))
            .flatten()
            .and_then(|(b, a)| {
                let dt = b.duration_since(a).as_secs_f32();
                (dt > 0.0).then(|| (self.ring_len - 1) as f32 / dt)
            })
            .unwrap_or(fps_average);

        let (mut sums, mut totals) = ([0.0_f64; 8], Vec::with_capacity(self.ring_len));
        for i in 0..self.ring_len {
            let t = self.ring[(start + i) % TELEMETRY_WINDOW].0;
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
        totals.sort_by(f32::total_cmp);
        let p99_idx = ((totals.len() as f32 * 0.99) as usize).min(totals.len().saturating_sub(1));
        let p99_total_ms = totals.get(p99_idx).copied().unwrap_or(0.0);
        let pipeline_delay_ms = self
            .nominal_fps
            .filter(|_| pipeline_delay_frames > 0)
            .map_or(0.0, |fps| {
                (f64::from(pipeline_delay_frames) * 1000.0 / fps) as f32
            });

        let (mut active_enc, mut any_enc, mut bp_ms) = (0.0_f32, 0.0_f32, 0.0_f32);
        let (mut bp_stalls, mut dropped) = (0u64, 0u64);
        let (mut abort_failed, mut abort_dropped, mut any_issue) = (false, false, false);
        for s in &sinks {
            if s.delivery == SinkDeliveryKind::Threaded {
                any_enc = any_enc.max(s.avg_consume_ms);
                if s.health != SinkHealth::Detached {
                    active_enc = active_enc.max(s.avg_consume_ms);
                }
            }
            bp_stalls += s.backpressure_stalls;
            bp_ms += s.backpressure_ms;
            dropped += s.frames_dropped;
            if s.error_policy == SinkPolicyKind::Abort {
                abort_failed |= s.health == SinkHealth::Failed;
                abort_dropped |= s.frames_dropped > 0;
            }
            any_issue |= !matches!(s.health, SinkHealth::Healthy | SinkHealth::Finished);
        }
        let status = if abort_failed {
            SessionHealthStatus::Failed
        } else if any_issue || dropped > 0 {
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
            pipeline_delay_frames,
            pipeline_delay_ms,
            bottleneck: classify_bottleneck(self.frame_count, avgs, avg_total_ms, &sinks),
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
                recording_unaffected: !abort_failed && !abort_dropped,
                sink_frames_dropped: dropped,
            },
            total_detections: self.total_detections,
            detections_per_frame: self.total_detections as f32 * inv,
            ball_presence_pct: self.ball_present_frames as f32 * inv * 100.0,
            active_tracks: self.active_tracks,
            gpu_name: self.gpu_name.clone(),
            encoder_name: self.encoder_name.clone(),
            decode_mode: self.decode_mode.clone(),
        }
    }
}

fn classify_bottleneck(
    frames: u64,
    avgs: [f32; 8],
    avg_total_ms: f32,
    sinks: &[SinkTelemetry],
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
    if frames == 0 || denom <= 0.0 {
        return B::Unknown;
    }
    let sink_paced = avgs[7] > 0.0
        && sinks.iter().any(|s| {
            s.delivery == SinkDeliveryKind::Threaded
                && !matches!(s.health, SinkHealth::Detached | SinkHealth::Failed)
                && s.backpressure_recent
                && s.avg_consume_ms >= denom * 0.90
        });
    if avgs[7] / denom >= 0.40 || sink_paced {
        return B::Sink;
    }
    let (best, ms) = KINDS
        .into_iter()
        .zip(avgs)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    if ms / denom >= 0.40 {
        best
    } else {
        B::Balanced
    }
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
        writeln!(f, "GPU:         {}", s.gpu_name)?;
        if let Some(enc) = &s.encoder_name {
            writeln!(f, "Encoder:     {enc}")?;
        }
        if let Some(dec) = &s.decode_mode {
            writeln!(f, "Decode:      {dec}")?;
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
}
