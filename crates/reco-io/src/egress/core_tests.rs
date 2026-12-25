//! Deterministic, transport-agnostic unit tests for `reco_io::egress`
//! (runs under `cargo test -p reco-io --no-default-features`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::engine::compute_reconnect_backoff;
use super::queue::QueueState;
use super::{
    EgressControl, EgressError, EgressOptions, EgressSender, LiveEgress, PacketKind, PacketMeta,
    PacketSink, StreamMonitor, StreamStatus, WaitResult, WriteContext,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct TestPacket {
    id: u64,
    payload_len: usize,
}

impl TestPacket {
    fn new(id: u64, payload_len: usize) -> Self {
        Self { id, payload_len }
    }
}

#[derive(Debug, Clone)]
struct Delivered {
    id: u64,
    meta: PacketMeta,
    discontinuity: bool,
}

#[derive(Default)]
struct ScriptedState {
    connect_outcomes: VecDeque<Result<(), EgressError>>,
    write_outcomes: VecDeque<Result<(), EgressError>>,
    idle_outcomes: VecDeque<Result<(), EgressError>>,
    finish_outcome: Option<Result<(), EgressError>>,
    delivered: Vec<Delivered>,
    connect_timestamps: Vec<Instant>,
    pause_write: bool,
    pause_after_next_write: bool,
    in_write: bool,
}

struct ScriptedControl {
    state: Mutex<ScriptedState>,
    cvar: Condvar,
    connect_calls: AtomicUsize,
    flush_calls: AtomicUsize,
    idle_calls: AtomicUsize,
    finish_calls: AtomicUsize,
}

impl Default for ScriptedControl {
    fn default() -> Self {
        Self {
            state: Mutex::new(ScriptedState::default()),
            cvar: Condvar::new(),
            connect_calls: AtomicUsize::new(0),
            flush_calls: AtomicUsize::new(0),
            idle_calls: AtomicUsize::new(0),
            finish_calls: AtomicUsize::new(0),
        }
    }
}

impl ScriptedControl {
    fn pause(&self) {
        self.state.lock().unwrap().pause_write = true;
    }

    fn resume(&self) {
        let mut s = self.state.lock().unwrap();
        s.pause_write = false;
        self.cvar.notify_all();
    }

    fn release_one_write(&self) {
        let mut s = self.state.lock().unwrap();
        s.pause_after_next_write = true;
        s.pause_write = false;
        self.cvar.notify_all();
    }

    fn wait_in_write(&self) {
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut s = self.state.lock().unwrap();
        while !s.in_write {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for sink to enter write");
            let (g, _) = self.cvar.wait_timeout(s, rem).unwrap();
            s = g;
        }
    }

    fn wait_delivered_count(&self, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut s = self.state.lock().unwrap();
        while s.delivered.len() < expected {
            let rem = deadline
                .checked_duration_since(Instant::now())
                .expect("timed out waiting for delivered packets");
            let (g, _) = self.cvar.wait_timeout(s, rem).unwrap();
            s = g;
        }
    }

    fn delivered(&self) -> Vec<Delivered> {
        self.state.lock().unwrap().delivered.clone()
    }
}

struct ScriptedSink {
    ctrl: Arc<ScriptedControl>,
}

impl ScriptedSink {
    fn new() -> (Self, Arc<ScriptedControl>) {
        let ctrl = Arc::new(ScriptedControl::default());
        (Self { ctrl: ctrl.clone() }, ctrl)
    }
}

impl PacketSink for ScriptedSink {
    type Packet = TestPacket;

    fn connect(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
        self.ctrl.connect_calls.fetch_add(1, Ordering::AcqRel);
        let mut s = self.ctrl.state.lock().unwrap();
        s.connect_timestamps.push(Instant::now());
        if let Some(res) = s.connect_outcomes.pop_front() {
            return res;
        }
        Ok(())
    }

    fn write(
        &mut self,
        packet: Self::Packet,
        ctx: WriteContext,
        control: &EgressControl,
    ) -> Result<(), EgressError> {
        {
            let mut s = self.ctrl.state.lock().unwrap();
            while s.pause_write {
                s.in_write = true;
                self.ctrl.cvar.notify_all();
                if control.is_cancelled() {
                    s.in_write = false;
                    return Err(EgressError::Cancelled);
                }
                let (g, _) = self
                    .ctrl
                    .cvar
                    .wait_timeout(s, Duration::from_millis(5))
                    .unwrap();
                s = g;
            }
            s.in_write = false;
            if s.pause_after_next_write {
                s.pause_after_next_write = false;
                s.pause_write = true;
            }
            if let Some(res) = s.write_outcomes.pop_front() {
                return res;
            }
            s.delivered.push(Delivered {
                id: packet.id,
                meta: ctx.meta,
                discontinuity: ctx.discontinuity,
            });
            self.ctrl.cvar.notify_all();
        }
        Ok(())
    }

    fn flush(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
        self.ctrl.flush_calls.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn poll_idle(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
        self.ctrl.idle_calls.fetch_add(1, Ordering::AcqRel);
        if let Some(res) = self.ctrl.state.lock().unwrap().idle_outcomes.pop_front() {
            return res;
        }
        Ok(())
    }

    fn finish(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
        self.ctrl.finish_calls.fetch_add(1, Ordering::AcqRel);
        if let Some(res) = self.ctrl.state.lock().unwrap().finish_outcome.take() {
            return res;
        }
        Ok(())
    }
}

fn wait_for_status(monitor: &StreamMonitor, pred: impl Fn(&StreamStatus) -> bool) -> StreamStatus {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let status = monitor.status();
        if pred(&status) {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for status; last={status:?}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn wait_for_cond(pred: impl Fn() -> bool, msg: &str) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !pred() {
        assert!(Instant::now() < deadline, "timed out: {msg}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn queue_evicts_stale_gops_for_fresh_idrs_under_count_and_byte_caps() {
    // 1. Fresh IDR evicts stale backlog instead of being dropped (count cap).
    {
        let (sink, ctrl) = ScriptedSink::new();
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_queue_packets: 3,
                max_queue_age: None,
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        // Deliver initial keyframe so stream is Live, then pause on K1.
        assert!(live.try_push(
            TestPacket::new(0, 100),
            PacketMeta::video(true, Some(0), 100)
        ));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        ctrl.pause();
        assert!(live.try_push(
            TestPacket::new(1, 100),
            PacketMeta::video(true, Some(33_000), 100)
        ));
        ctrl.wait_in_write();

        // Fill queue with stale GOP [K10, P11, P12] (3/3 slots).
        assert!(live.try_push(
            TestPacket::new(10, 100),
            PacketMeta::video(true, Some(66_000), 100)
        ));
        assert!(live.try_push(
            TestPacket::new(11, 100),
            PacketMeta::video(false, Some(99_000), 100)
        ));
        assert!(live.try_push(
            TestPacket::new(12, 100),
            PacketMeta::video(false, Some(132_000), 100)
        ));
        assert_eq!(monitor.queue_depth(), 3);

        // Fresh IDR K20 arrives while queue is full: MUST evict stale [K10, P11, P12] and admit K20!
        assert!(live.try_push(
            TestPacket::new(20, 100),
            PacketMeta::video(true, Some(165_000), 100)
        ));
        assert!(live.try_push(
            TestPacket::new(21, 100),
            PacketMeta::audio(Some(165_000), 100)
        ));
        assert_eq!(monitor.dropped_packets(), 3);
        assert_eq!(monitor.queue_depth(), 2);

        ctrl.resume();
        assert_eq!(live.finish(), StreamStatus::Finished);

        let delivered = ctrl.delivered();
        let ids: Vec<(u64, bool)> = delivered.iter().map(|d| (d.id, d.discontinuity)).collect();
        assert_eq!(
            ids,
            vec![(0, false), (1, false), (20, true), (21, false)],
            "fresh IDR must evict stale GOP and carry discontinuity"
        );
    }

    // 2. Multi-GOP non-keyframe overflow evicts older GOP and preserves newest GOP + its audio.
    {
        let (sink, ctrl) = ScriptedSink::new();
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_queue_packets: 6,
                max_queue_bytes: 600,
                max_queue_age: None,
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        assert!(live.try_push(TestPacket::new(0, 50), PacketMeta::video(true, Some(0), 50)));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        ctrl.pause();
        assert!(live.try_push(
            TestPacket::new(1, 50),
            PacketMeta::video(true, Some(33_000), 50)
        ));
        ctrl.wait_in_write();

        // Queue holds GOP A [10(K), 11(P), 12(A)] (300 B) + GOP B [20(K), 21(P), 22(A)] (300 B).
        assert!(live.try_push(
            TestPacket::new(10, 100),
            PacketMeta::video(true, Some(100_000), 100)
        ));
        assert!(live.try_push(
            TestPacket::new(11, 100),
            PacketMeta::video(false, Some(133_000), 100)
        ));
        assert!(live.try_push(
            TestPacket::new(12, 100),
            PacketMeta::audio(Some(133_000), 100)
        ));
        assert!(live.try_push(
            TestPacket::new(20, 100),
            PacketMeta::video(true, Some(200_000), 100)
        ));
        assert!(live.try_push(
            TestPacket::new(21, 100),
            PacketMeta::video(false, Some(233_000), 100)
        ));
        assert!(live.try_push(
            TestPacket::new(22, 100),
            PacketMeta::audio(Some(233_000), 100)
        ));

        // Incoming P23 belongs to GOP B: evicts stale GOP A [10, 11, 12] and keeps intact GOP B!
        assert!(live.try_push(
            TestPacket::new(23, 100),
            PacketMeta::video(false, Some(266_000), 100)
        ));
        assert_eq!(monitor.dropped_packets(), 3);
        assert_eq!(monitor.queue_depth(), 4);

        ctrl.resume();
        assert_eq!(live.finish(), StreamStatus::Finished);

        let delivered = ctrl.delivered();
        let ids: Vec<(u64, PacketKind, bool)> = delivered
            .iter()
            .map(|d| (d.id, d.meta.kind, d.discontinuity))
            .collect();
        assert_eq!(
            ids,
            vec![
                (0, PacketKind::Video, false),
                (1, PacketKind::Video, false),
                (20, PacketKind::Video, true),
                (21, PacketKind::Video, false),
                (22, PacketKind::Audio, false),
                (23, PacketKind::Video, false),
            ]
        );
    }

    // 3. Byte cap eviction on single-GOP tail overflow keeps awaiting_keyframe consistent (no torn GOP).
    {
        let (sink, ctrl) = ScriptedSink::new();
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_queue_packets: 16,
                max_queue_bytes: 250,
                max_queue_age: None,
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        assert!(live.try_push(TestPacket::new(0, 50), PacketMeta::video(true, Some(0), 50)));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        ctrl.pause();
        assert!(live.try_push(
            TestPacket::new(1, 50),
            PacketMeta::video(true, Some(33_000), 50)
        ));
        ctrl.wait_in_write();

        // Single GOP [10(K, 100B), 11(P, 100B)] fits (200/250B).
        assert!(live.try_push(
            TestPacket::new(10, 100),
            PacketMeta::video(true, Some(66_000), 100)
        ));
        assert!(live.try_push(
            TestPacket::new(11, 100),
            PacketMeta::video(false, Some(99_000), 100)
        ));
        // P12 (100B) would bring bytes to 300 > 250 with no newer GOP -> rejected at tail, awaiting_keyframe = true.
        assert!(!live.try_push(
            TestPacket::new(12, 100),
            PacketMeta::video(false, Some(132_000), 100)
        ));
        // P13 (10B) would fit in bytes (210 <= 250) BUT MUST STILL be dropped to avoid a torn GOP!
        assert!(!live.try_push(
            TestPacket::new(13, 10),
            PacketMeta::video(false, Some(165_000), 10)
        ));

        // Drain [1, 10, 11] then push K20 -> resumes cleanly with discontinuity.
        ctrl.resume();
        ctrl.wait_delivered_count(4);
        assert!(!live.try_push(
            TestPacket::new(14, 10),
            PacketMeta::video(false, Some(198_000), 10)
        ));
        assert!(live.try_push(
            TestPacket::new(20, 100),
            PacketMeta::video(true, Some(231_000), 100)
        ));
        assert_eq!(live.finish(), StreamStatus::Finished);

        let ids: Vec<(u64, bool)> = ctrl
            .delivered()
            .iter()
            .map(|d| (d.id, d.discontinuity))
            .collect();
        assert_eq!(
            ids,
            vec![(0, false), (1, false), (10, false), (11, false), (20, true)]
        );
    }

    // 4. 3-GOP overflow snaps straight to the newest complete GOP 3 (evicting both GOP 1 and GOP 2).
    {
        let (sink, ctrl) = ScriptedSink::new();
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_queue_packets: 9,
                max_queue_age: None,
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        ctrl.pause();
        assert!(live.try_push(
            TestPacket::new(1, 32),
            PacketMeta::video(true, Some(33_000), 32)
        ));
        ctrl.wait_in_write();

        // Fill all 9 slots with 3 complete GOPs: GOP1 [10,11,12], GOP2 [20,21,22], GOP3 [30,31,32].
        for (base, pts_base) in [(10u64, 100_000i64), (20, 200_000), (30, 300_000)] {
            assert!(live.try_push(
                TestPacket::new(base, 32),
                PacketMeta::video(true, Some(pts_base), 32)
            ));
            assert!(live.try_push(
                TestPacket::new(base + 1, 32),
                PacketMeta::video(false, Some(pts_base + 33_000), 32)
            ));
            assert!(live.try_push(
                TestPacket::new(base + 2, 32),
                PacketMeta::audio(Some(pts_base + 33_000), 32)
            ));
        }
        assert_eq!(monitor.queue_depth(), 9);

        // Overflowing with P33 (part of GOP3) MUST drop BOTH GOP1 & GOP2 and retain intact GOP3.
        assert!(live.try_push(
            TestPacket::new(33, 32),
            PacketMeta::video(false, Some(366_000), 32)
        ));
        assert_eq!(monitor.dropped_packets(), 6);
        assert_eq!(monitor.queue_depth(), 4);

        ctrl.resume();
        assert_eq!(live.finish(), StreamStatus::Finished);

        let ids: Vec<(u64, PacketKind, bool)> = ctrl
            .delivered()
            .iter()
            .map(|d| (d.id, d.meta.kind, d.discontinuity))
            .collect();
        assert_eq!(
            ids,
            vec![
                (0, PacketKind::Video, false),
                (1, PacketKind::Video, false),
                (30, PacketKind::Video, true),
                (31, PacketKind::Video, false),
                (32, PacketKind::Audio, false),
                (33, PacketKind::Video, false),
            ]
        );
    }
}

#[test]
fn queue_age_eviction_wall_clock_and_media_span() {
    // 1. Media PTS span eviction evicts old GOPs when newest PTS exceeds `max_queue_age`.
    {
        let (sink, ctrl) = ScriptedSink::new();
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_queue_packets: 32,
                max_queue_age: Some(Duration::from_secs(1)),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        assert!(live.try_push(TestPacket::new(0, 64), PacketMeta::video(true, Some(0), 64)));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        ctrl.pause();
        assert!(live.try_push(
            TestPacket::new(1, 64),
            PacketMeta::video(true, Some(100_000), 64)
        ));
        ctrl.wait_in_write();

        // Enqueue GOP A at [200ms, 500ms] and GOP B at [1200ms, 1500ms].
        assert!(live.try_push(
            TestPacket::new(10, 64),
            PacketMeta::video(true, Some(200_000), 64)
        ));
        assert!(live.try_push(
            TestPacket::new(11, 64),
            PacketMeta::video(false, Some(500_000), 64)
        ));
        assert!(live.try_push(
            TestPacket::new(20, 64),
            PacketMeta::video(true, Some(1_200_000), 64)
        ));
        assert!(live.try_push(
            TestPacket::new(21, 64),
            PacketMeta::video(false, Some(1_500_000), 64)
        ));
        // Pushing P22 at 1_600ms makes 10(200ms) lag by 1.4s > 1.0s -> evicts entire GOP A [10, 11],
        // retaining intact GOP B [20, 21, 22].
        assert!(live.try_push(
            TestPacket::new(22, 64),
            PacketMeta::video(false, Some(1_600_000), 64)
        ));
        assert_eq!(monitor.dropped_packets(), 2);

        ctrl.resume();
        assert_eq!(live.finish(), StreamStatus::Finished);
        let ids: Vec<(u64, bool)> = ctrl
            .delivered()
            .iter()
            .map(|d| (d.id, d.discontinuity))
            .collect();
        assert_eq!(
            ids,
            vec![(0, false), (1, false), (20, true), (21, false), (22, false),]
        );
    }

    // 2. Wall-clock age eviction drops expired queued packets on pop when sink stalls.
    {
        let (sink, ctrl) = ScriptedSink::new();
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_queue_packets: 16,
                max_queue_age: Some(Duration::from_millis(45)),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        assert!(live.try_push(TestPacket::new(0, 64), PacketMeta::video(true, Some(0), 64)));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        ctrl.pause();
        assert!(live.try_push(
            TestPacket::new(1, 64),
            PacketMeta::video(true, Some(33_000), 64)
        ));
        ctrl.wait_in_write();

        // Enqueue GOP that will go stale in wall-clock time while sink stays paused.
        assert!(live.try_push(
            TestPacket::new(10, 64),
            PacketMeta::video(true, Some(66_000), 64)
        ));
        assert!(live.try_push(
            TestPacket::new(11, 64),
            PacketMeta::video(false, Some(99_000), 64)
        ));

        std::thread::sleep(Duration::from_millis(65));
        ctrl.resume();
        ctrl.wait_delivered_count(2);
        wait_for_cond(
            || monitor.dropped_packets() == 2,
            "expired GOP evicted on pop",
        );

        // Fresh keyframe after expiration delivers cleanly with discontinuity.
        assert!(live.try_push(
            TestPacket::new(20, 64),
            PacketMeta::video(true, Some(132_000), 64)
        ));
        assert_eq!(live.finish(), StreamStatus::Finished);
        let ids: Vec<(u64, bool)> = ctrl
            .delivered()
            .iter()
            .map(|d| (d.id, d.discontinuity))
            .collect();
        assert_eq!(ids, vec![(0, false), (1, false), (20, true)]);
    }

    // 3. Out-of-order lagging audio arriving behind newer video past `max_queue_age` is dropped
    //    without breaking video GOP dependencies or triggering keyframe gating.
    {
        let (sink, ctrl) = ScriptedSink::new();
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_queue_packets: 16,
                max_queue_age: Some(Duration::from_secs(1)),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        assert!(live.try_push(
            TestPacket::new(0, 32),
            PacketMeta::video(true, Some(2_000_000), 32)
        ));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        // Delayed audio at 500 ms lags 2000 ms by 1.5 s > 1.0 s -> rejected cleanly,
        // bumping recovery_generation & arming discontinuity without gating video P-frames.
        assert!(!live.try_push(TestPacket::new(1, 32), PacketMeta::audio(Some(500_000), 32)));
        assert_eq!(monitor.dropped_packets(), 1);
        assert!(matches!(
            monitor.status(),
            StreamStatus::Degraded { dropped_packets: 1 }
        ));

        // Stale out-of-order video IDR at 500 ms (lags 2000 ms by 1.5 s > 1.0 s) is ALSO rejected
        // so it can never displace fresh media!
        assert!(!live.try_push(
            TestPacket::new(99, 32),
            PacketMeta::video(true, Some(500_000), 32)
        ));
        assert_eq!(monitor.dropped_packets(), 2);

        // Next video P-frame at 2033 ms MUST still be accepted (video GOP intact) with discontinuity!
        assert!(live.try_push(
            TestPacket::new(2, 32),
            PacketMeta::video(false, Some(2_033_000), 32)
        ));
        // On-time audio at 2033 ms is also accepted.
        assert!(live.try_push(
            TestPacket::new(3, 32),
            PacketMeta::audio(Some(2_033_000), 32)
        ));
        // Post-drop fresh video IDR recovers Degraded -> Live.
        assert!(live.try_push(
            TestPacket::new(4, 32),
            PacketMeta::video(true, Some(2_066_000), 32)
        ));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
        assert_eq!(live.finish(), StreamStatus::Finished);

        let delivered: Vec<(u64, bool)> = ctrl
            .delivered()
            .iter()
            .map(|d| (d.id, d.discontinuity))
            .collect();
        assert_eq!(
            delivered,
            vec![(0, false), (2, true), (3, false), (4, false)]
        );
    }

    // 4. Expiring K1 from front while pre-drop K2 was already queued keeps K2's pre-drop
    //    recovery generation so K2 does NOT prematurely clear Degraded before post-drop K3.
    {
        let (sink, ctrl) = ScriptedSink::new();
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_queue_packets: 16,
                max_queue_age: Some(Duration::from_secs(1)),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        ctrl.pause();
        assert!(live.try_push(
            TestPacket::new(1, 32),
            PacketMeta::video(true, Some(100_000), 32)
        ));
        ctrl.wait_in_write();

        // Queue [K1(200ms), K2(1200ms)], then push P2(1500ms) -> K1 expires & is evicted.
        assert!(live.try_push(
            TestPacket::new(10, 32),
            PacketMeta::video(true, Some(200_000), 32)
        ));
        assert!(live.try_push(
            TestPacket::new(20, 32),
            PacketMeta::video(true, Some(1_200_000), 32)
        ));
        assert!(live.try_push(
            TestPacket::new(21, 32),
            PacketMeta::video(false, Some(1_500_000), 32)
        ));
        assert!(matches!(
            monitor.status(),
            StreamStatus::Degraded { dropped_packets: 1 }
        ));

        // Release K1(in-flight), K2(pre-drop), and P2(post-drop): status MUST remain Degraded
        // because K2 was queued BEFORE K1 was dropped!
        ctrl.resume();
        ctrl.wait_delivered_count(4);
        assert!(
            matches!(monitor.status(), StreamStatus::Degraded { .. }),
            "pre-drop queued K2 must not prematurely clear Degraded; got {:?}",
            monitor.status()
        );

        // Post-drop fresh keyframe K3 clears Degraded -> Live!
        assert!(live.try_push(
            TestPacket::new(30, 32),
            PacketMeta::video(true, Some(1_600_000), 32)
        ));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
        assert_eq!(live.finish(), StreamStatus::Finished);
    }
}

#[test]
fn oversized_single_packet_is_rejected_deterministically_without_livelock() {
    let (sink, ctrl) = ScriptedSink::new();
    let mut live = LiveEgress::spawn(
        sink,
        EgressOptions {
            max_queue_packets: 8,
            max_queue_bytes: 128,
            max_queue_age: None,
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();

    assert!(live.try_push(TestPacket::new(0, 64), PacketMeta::video(true, Some(0), 64)));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

    // Single keyframe larger than the entire queue byte budget is rejected deterministically.
    assert!(!live.try_push(
        TestPacket::new(1, 512),
        PacketMeta::video(true, Some(33_000), 512)
    ));
    assert_eq!(monitor.dropped_packets(), 1);
    assert!(matches!(
        monitor.status(),
        StreamStatus::Degraded { dropped_packets: 1 }
    ));

    // Follow-up delta frame must remain gated until a within-budget keyframe arrives.
    assert!(!live.try_push(
        TestPacket::new(2, 32),
        PacketMeta::video(false, Some(66_000), 32)
    ));
    assert!(live.try_push(
        TestPacket::new(3, 64),
        PacketMeta::video(true, Some(99_000), 64)
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    assert_eq!(live.finish(), StreamStatus::Finished);

    let ids: Vec<(u64, bool)> = ctrl
        .delivered()
        .iter()
        .map(|d| (d.id, d.discontinuity))
        .collect();
    assert_eq!(ids, vec![(0, false), (3, true)]);
}

#[test]
fn evicted_packets_drop_outside_queue_mutex() {
    struct ReentrantDropPacket {
        id: u64,
        sender: Option<EgressSender<ReentrantDropPacket>>,
        drops_seen: Arc<AtomicUsize>,
    }

    impl Drop for ReentrantDropPacket {
        fn drop(&mut self) {
            self.drops_seen.fetch_add(1, Ordering::AcqRel);
            if let Some(sender) = self.sender.take() {
                // Re-entering the queue lock via `try_push` and `request_flush` inside `Drop`
                // would immediately deadlock if `Drop` executed while the queue mutex was held.
                let _ = sender.try_push(
                    ReentrantDropPacket {
                        id: 999,
                        sender: None,
                        drops_seen: Arc::clone(&self.drops_seen),
                    },
                    PacketMeta::video(false, Some(999_000), 16),
                );
                sender.request_flush();
            }
        }
    }

    struct PausingSink {
        paused: Arc<(Mutex<bool>, Condvar)>,
        in_write: Arc<AtomicBool>,
    }

    impl PacketSink for PausingSink {
        type Packet = ReentrantDropPacket;

        fn connect(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
            Ok(())
        }

        fn write(
            &mut self,
            mut packet: Self::Packet,
            _ctx: WriteContext,
            control: &EgressControl,
        ) -> Result<(), EgressError> {
            // Avoid re-entering during normal sink delivery; we specifically test eviction drops.
            packet.sender = None;
            let (lock, cvar) = &*self.paused;
            let mut g = lock.lock().unwrap();
            while *g {
                self.in_write.store(true, Ordering::Release);
                if control.is_cancelled() {
                    return Err(EgressError::Cancelled);
                }
                let (next, _) = cvar.wait_timeout(g, Duration::from_millis(5)).unwrap();
                g = next;
            }
            let _ = packet.id;
            Ok(())
        }

        fn finish(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
            Ok(())
        }
    }

    let paused = Arc::new((Mutex::new(true), Condvar::new()));
    let in_write = Arc::new(AtomicBool::new(false));
    let drops_seen = Arc::new(AtomicUsize::new(0));
    let mut live = LiveEgress::spawn(
        PausingSink {
            paused: Arc::clone(&paused),
            in_write: Arc::clone(&in_write),
        },
        EgressOptions {
            max_queue_packets: 2,
            max_queue_age: None,
            ..Default::default()
        },
    )
    .unwrap();
    let sender = live.sender();

    // Packet 0 enters paused `write()`.
    assert!(sender.try_push(
        ReentrantDropPacket {
            id: 0,
            sender: None,
            drops_seen: Arc::clone(&drops_seen),
        },
        PacketMeta::video(true, Some(0), 16),
    ));
    wait_for_cond(
        || in_write.load(Ordering::Acquire),
        "sink entered paused write",
    );

    // Fill queue [1(K), 2(P)], both armed with re-entrant Drop hooks.
    assert!(sender.try_push(
        ReentrantDropPacket {
            id: 1,
            sender: Some(sender.clone()),
            drops_seen: Arc::clone(&drops_seen),
        },
        PacketMeta::video(true, Some(33_000), 16),
    ));
    assert!(sender.try_push(
        ReentrantDropPacket {
            id: 2,
            sender: Some(sender.clone()),
            drops_seen: Arc::clone(&drops_seen),
        },
        PacketMeta::video(false, Some(66_000), 16),
    ));

    // Trigger front eviction by pushing fresh keyframe 3 (must drop 1 & 2 outside lock!).
    assert!(sender.try_push(
        ReentrantDropPacket {
            id: 3,
            sender: Some(sender.clone()),
            drops_seen: Arc::clone(&drops_seen),
        },
        PacketMeta::video(true, Some(99_000), 16),
    ));
    assert!(drops_seen.load(Ordering::Acquire) >= 2);

    // Trigger close/cancel drain outside lock while 3 is still queued.
    *paused.0.lock().unwrap() = false;
    paused.1.notify_all();
    assert_eq!(live.cancel(), StreamStatus::Cancelled);
}

#[test]
fn retry_classification_fatal_vs_transient_and_capped_exponential_backoff() {
    // 0. Deterministic unit verification of capped exponential backoff with jitter.
    let mut rng = 0x1234_5678_9abc_def0;
    let initial = Duration::from_millis(20);
    let max = Duration::from_millis(100);
    let d1 = compute_reconnect_backoff(initial, max, 1, &mut rng);
    let d2 = compute_reconnect_backoff(initial, max, 2, &mut rng);
    let d3 = compute_reconnect_backoff(initial, max, 3, &mut rng);
    let d4 = compute_reconnect_backoff(initial, max, 4, &mut rng);
    let d50 = compute_reconnect_backoff(initial, max, 50, &mut rng);
    assert!((Duration::from_millis(15)..=Duration::from_millis(20)).contains(&d1));
    assert!((Duration::from_millis(30)..=Duration::from_millis(40)).contains(&d2));
    assert!((Duration::from_millis(60)..=Duration::from_millis(80)).contains(&d3));
    assert!((Duration::from_millis(75)..=Duration::from_millis(100)).contains(&d4));
    assert!((Duration::from_millis(75)..=Duration::from_millis(100)).contains(&d50));

    // 1. Fatal and InvalidConfig errors fail immediately with 0 reconnect attempts.
    for fatal_err in [
        EgressError::InvalidConfig("bad url".into()),
        EgressError::Fatal("auth rejected".into()),
    ] {
        assert!(!fatal_err.is_retryable());
        let (sink, ctrl) = ScriptedSink::new();
        ctrl.state
            .lock()
            .unwrap()
            .connect_outcomes
            .push_back(Err(fatal_err));
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_reconnect_attempts: Some(5),
                initial_reconnect_backoff: Duration::from_millis(10),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();
        let status = wait_for_status(&monitor, |s| matches!(s, StreamStatus::Failed(_)));
        assert!(matches!(status, StreamStatus::Failed(_)));
        assert_eq!(ctrl.connect_calls.load(Ordering::Acquire), 1);
        assert_eq!(monitor.reconnect_attempts(), 0);
        assert_eq!(monitor.successful_reconnects(), 0);
        let _ = live.finish();
    }

    // 2. Transient errors retry with exponential backoff up to `Some(3)` then fail.
    {
        assert!(EgressError::Transport("reset".into()).is_retryable());
        let (sink, ctrl) = ScriptedSink::new();
        {
            let mut s = ctrl.state.lock().unwrap();
            for _ in 0..4 {
                s.connect_outcomes
                    .push_back(Err(EgressError::Transport("connection reset".into())));
            }
        }
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_reconnect_attempts: Some(3),
                initial_reconnect_backoff: Duration::from_millis(15),
                max_reconnect_backoff: Duration::from_millis(60),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Failed(_)));
        assert_eq!(ctrl.connect_calls.load(Ordering::Acquire), 4);
        assert_eq!(monitor.reconnect_attempts(), 3);
        assert_eq!(monitor.successful_reconnects(), 0);

        let ts = ctrl.state.lock().unwrap().connect_timestamps.clone();
        assert_eq!(ts.len(), 4);
        let gap1 = ts[1].saturating_duration_since(ts[0]);
        let gap2 = ts[2].saturating_duration_since(ts[1]);
        let gap3 = ts[3].saturating_duration_since(ts[2]);
        assert!(gap1 >= Duration::from_millis(9), "gap1={gap1:?}");
        assert!(gap2 >= Duration::from_millis(20), "gap2={gap2:?}");
        assert!(gap3 >= Duration::from_millis(40), "gap3={gap3:?}");
        let _ = live.finish();
    }

    // 3. `max_reconnect_attempts: None` retries indefinitely until cancelled.
    {
        let (sink, ctrl) = ScriptedSink::new();
        {
            let mut s = ctrl.state.lock().unwrap();
            for _ in 0..20 {
                s.connect_outcomes
                    .push_back(Err(EgressError::Transport("unreachable".into())));
            }
        }
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_reconnect_attempts: None,
                initial_reconnect_backoff: Duration::from_millis(2),
                max_reconnect_backoff: Duration::from_millis(4),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();
        wait_for_cond(
            || monitor.reconnect_attempts() >= 5,
            "unlimited retries exceeded 5 attempts",
        );
        assert_eq!(live.cancel(), StreamStatus::Cancelled);
        assert_eq!(monitor.status(), StreamStatus::Cancelled);
    }
}

#[test]
fn retry_budget_resets_only_after_sustained_live_publishing() {
    // 1. Flapping connection (connect succeeds, immediate write fails) MUST NOT reset retry budget.
    {
        let (sink, ctrl) = ScriptedSink::new();
        {
            let mut s = ctrl.state.lock().unwrap();
            for _ in 0..3 {
                s.write_outcomes
                    .push_back(Err(EgressError::Transport("broken pipe".into())));
            }
        }
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_reconnect_attempts: Some(2),
                initial_reconnect_backoff: Duration::from_millis(5),
                max_reconnect_backoff: Duration::from_millis(10),
                sustained_live_reset: Duration::from_secs(10),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        // Feed fresh keyframes whenever queue drains so each connect attempts a write and fails.
        for i in 0..10u64 {
            let _ = live.try_push(
                TestPacket::new(i, 32),
                PacketMeta::video(true, Some(i as i64 * 33_000), 32),
            );
            std::thread::sleep(Duration::from_millis(8));
            if matches!(monitor.status(), StreamStatus::Failed(_)) {
                break;
            }
        }
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Failed(_)));
        assert_eq!(monitor.reconnect_attempts(), 2);
        assert_eq!(monitor.successful_reconnects(), 2);
        assert_eq!(ctrl.connect_calls.load(Ordering::Acquire), 3);
        let _ = live.finish();
    }

    // 2. Sustained live publishing >= `sustained_live_reset` resets retry budget for later outages.
    {
        let (sink, ctrl) = ScriptedSink::new();
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_reconnect_attempts: Some(1),
                initial_reconnect_backoff: Duration::from_millis(5),
                max_reconnect_backoff: Duration::from_millis(10),
                sustained_live_reset: Duration::from_millis(40),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        // Establish initial Live state and sustain past `sustained_live_reset`.
        assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        // Trigger 3 separate single-failure outages, each followed by >50ms of sustained publishing.
        let mut next_id = 1u64;
        for outage in 1..=3u64 {
            ctrl.state
                .lock()
                .unwrap()
                .write_outcomes
                .push_back(Err(EgressError::Transport("transient blip".into())));
            assert!(live.try_push(
                TestPacket::new(next_id, 32),
                PacketMeta::video(true, Some(next_id as i64 * 33_000), 32),
            ));
            next_id += 1;

            wait_for_cond(
                || monitor.successful_reconnects() >= outage,
                "reconnect succeeded",
            );

            // Publish cleanly for > sustained_live_reset (40ms).
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(55) {
                assert!(live.try_push(
                    TestPacket::new(next_id, 32),
                    PacketMeta::video(true, Some(next_id as i64 * 33_000), 32),
                ));
                next_id += 1;
                std::thread::sleep(Duration::from_millis(10));
            }
            wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
        }

        assert_eq!(monitor.reconnect_attempts(), 3);
        assert_eq!(monitor.successful_reconnects(), 3);
        assert_eq!(live.finish(), StreamStatus::Finished);
    }

    // 3. One packet + idle time past `sustained_live_reset` + failed `poll_idle` MUST NOT
    //    reset the retry counter (only sustained active healthy writes reset it).
    {
        let (sink, ctrl) = ScriptedSink::new();
        // Initial write fails once (consuming the single retry attempt), then reconnect succeeds.
        ctrl.state
            .lock()
            .unwrap()
            .write_outcomes
            .push_back(Err(EgressError::Transport("first drop".into())));
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_reconnect_attempts: Some(1),
                initial_reconnect_backoff: Duration::from_millis(5),
                max_reconnect_backoff: Duration::from_millis(10),
                sustained_live_reset: Duration::from_millis(30),
                idle_poll_interval: Some(Duration::from_millis(10)),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        // Trigger the 1 allowed reconnect, then publish only ONE packet to enter Live.
        assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_cond(
            || monitor.successful_reconnects() == 1,
            "first reconnect succeeded",
        );
        assert!(live.try_push(
            TestPacket::new(1, 32),
            PacketMeta::video(true, Some(33_000), 32)
        ));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        // Stay idle longer than `sustained_live_reset` (30ms) with NO further writes, then
        // fail `poll_idle`: retry budget must NOT have reset, so it must fail immediately!
        std::thread::sleep(Duration::from_millis(50));
        ctrl.state
            .lock()
            .unwrap()
            .idle_outcomes
            .push_back(Err(EgressError::Transport("idle disconnect".into())));
        let status = wait_for_status(&monitor, |s| matches!(s, StreamStatus::Failed(_)));
        assert!(matches!(status, StreamStatus::Failed(_)));
        assert_eq!(
            monitor.reconnect_attempts(),
            1,
            "idle wait after a single packet must not reset retry budget"
        );
        let _ = live.finish();
    }

    // 4. 1 write -> idle >= sustained_live_reset -> 1 write -> fail MUST NOT reset retries.
    {
        let (sink, ctrl) = ScriptedSink::new();
        ctrl.state
            .lock()
            .unwrap()
            .write_outcomes
            .push_back(Err(EgressError::Transport("initial drop".into())));
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_reconnect_attempts: Some(1),
                initial_reconnect_backoff: Duration::from_millis(5),
                max_reconnect_backoff: Duration::from_millis(10),
                sustained_live_reset: Duration::from_millis(30),
                idle_poll_interval: None,
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        // Exhaust the 1 retry attempt and reconnect.
        assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_cond(
            || monitor.successful_reconnects() == 1,
            "first reconnect succeeded",
        );

        // Write 1 -> sit idle past sustained_live_reset -> Write 2 -> Write 3 fails.
        assert!(live.try_push(
            TestPacket::new(1, 32),
            PacketMeta::video(true, Some(33_000), 32)
        ));
        ctrl.wait_delivered_count(1);
        std::thread::sleep(Duration::from_millis(45));
        assert!(live.try_push(
            TestPacket::new(2, 32),
            PacketMeta::video(true, Some(66_000), 32)
        ));
        ctrl.wait_delivered_count(2);

        ctrl.state
            .lock()
            .unwrap()
            .write_outcomes
            .push_back(Err(EgressError::Transport("post-idle failure".into())));
        assert!(live.try_push(
            TestPacket::new(3, 32),
            PacketMeta::video(true, Some(99_000), 32)
        ));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Failed(_)));
        assert_eq!(
            monitor.reconnect_attempts(),
            1,
            "idle stretch between two writes must not credit sustained_live_reset"
        );
        let _ = live.finish();
    }

    // 5. 1 write -> blocked write taking >= sustained_live_reset -> fail MUST NOT reset retries.
    {
        let (sink, ctrl) = ScriptedSink::new();
        ctrl.state
            .lock()
            .unwrap()
            .write_outcomes
            .push_back(Err(EgressError::Transport("initial drop".into())));
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                max_reconnect_attempts: Some(1),
                initial_reconnect_backoff: Duration::from_millis(5),
                max_reconnect_backoff: Duration::from_millis(10),
                sustained_live_reset: Duration::from_millis(30),
                idle_poll_interval: None,
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_cond(
            || monitor.successful_reconnects() == 1,
            "first reconnect succeeded",
        );

        // Write 1 succeeds quickly; Write 2 blocks inside `write()` for > sustained_live_reset!
        assert!(live.try_push(
            TestPacket::new(1, 32),
            PacketMeta::video(true, Some(33_000), 32)
        ));
        ctrl.wait_delivered_count(1);

        ctrl.pause();
        assert!(live.try_push(
            TestPacket::new(2, 32),
            PacketMeta::video(true, Some(66_000), 32)
        ));
        ctrl.wait_in_write();
        std::thread::sleep(Duration::from_millis(45));
        ctrl.resume();
        ctrl.wait_delivered_count(2);

        ctrl.state
            .lock()
            .unwrap()
            .write_outcomes
            .push_back(Err(EgressError::Transport("post-stall failure".into())));
        assert!(live.try_push(
            TestPacket::new(3, 32),
            PacketMeta::video(true, Some(99_000), 32)
        ));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Failed(_)));
        assert_eq!(
            monitor.reconnect_attempts(),
            1,
            "a single blocked write spanning sustained_live_reset must not reset retry budget"
        );
        let _ = live.finish();
    }
}

#[test]
fn honest_live_state_initial_keyframe_gating_and_recovery_generation() {
    let (sink, ctrl) = ScriptedSink::new();
    let mut live = LiveEgress::spawn(
        sink,
        EgressOptions {
            max_queue_packets: 2,
            max_queue_age: None,
            require_initial_keyframe: true,
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();

    // Wait for connect() to run; status MUST stay Connecting until media is delivered.
    wait_for_cond(
        || ctrl.connect_calls.load(Ordering::Acquire) == 1,
        "initial connect completed",
    );
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(monitor.status(), StreamStatus::Connecting);

    // Pre-keyframe P-frame and pre-keyframe audio are gated and dropped; still Connecting.
    assert!(!live.try_push(
        TestPacket::new(1, 32),
        PacketMeta::video(false, Some(0), 32)
    ));
    assert!(!live.try_push(TestPacket::new(2, 32), PacketMeta::audio(Some(0), 32)));
    assert_eq!(monitor.dropped_packets(), 2);
    assert_eq!(monitor.status(), StreamStatus::Connecting);

    // First video IDR is accepted and delivered without discontinuity -> transitions to Live!
    assert!(live.try_push(
        TestPacket::new(3, 32),
        PacketMeta::video(true, Some(33_000), 32)
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    assert_eq!(ctrl.delivered()[0].id, 3);
    assert!(!ctrl.delivered()[0].discontinuity);

    // Now verify recovery generation: an older in-flight keyframe K10 queued BEFORE a drop
    // cannot falsely clear `Degraded -> Live` even after K20 has been queued and cleared `awaiting_keyframe`!
    ctrl.pause();
    assert!(live.try_push(
        TestPacket::new(10, 32),
        PacketMeta::video(true, Some(66_000), 32)
    ));
    ctrl.wait_in_write();

    // Fill queue [11(P), 12(P)], then overflow 13(P) -> bumps recovery_generation & sets Degraded.
    assert!(live.try_push(
        TestPacket::new(11, 32),
        PacketMeta::video(false, Some(99_000), 32)
    ));
    assert!(live.try_push(
        TestPacket::new(12, 32),
        PacketMeta::video(false, Some(132_000), 32)
    ));
    assert!(!live.try_push(
        TestPacket::new(13, 32),
        PacketMeta::video(false, Some(165_000), 32)
    ));
    assert!(matches!(monitor.status(), StreamStatus::Degraded { .. }));

    // Push fresh K20 while K10 is STILL paused in `write()`: K20 evicts [11, 12] and clears
    // `awaiting_keyframe = false`, yet K10's generation predates the drop!
    assert!(live.try_push(
        TestPacket::new(20, 32),
        PacketMeta::video(true, Some(198_000), 32)
    ));

    // Release ONLY K10 (sink pauses again before K20): status MUST STAY Degraded!
    ctrl.release_one_write();
    ctrl.wait_delivered_count(2);
    ctrl.wait_in_write();
    assert!(
        matches!(monitor.status(), StreamStatus::Degraded { .. }),
        "stale in-flight keyframe K10 must not clear Degraded before K20 is written; got {:?}",
        monitor.status()
    );

    // Now release K20 -> transitions cleanly to Live!
    ctrl.resume();
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    assert_eq!(live.finish(), StreamStatus::Finished);
}

#[test]
fn discontinuity_signaled_after_reconnect_and_jumps_to_newest_gop() {
    let (sink, ctrl) = ScriptedSink::new();
    let mut live = LiveEgress::spawn(
        sink,
        EgressOptions {
            max_queue_packets: 16,
            max_queue_age: None,
            max_reconnect_attempts: Some(2),
            initial_reconnect_backoff: Duration::from_millis(5),
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();

    assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

    // Pause on packet 1, which will fail with a transient transport error once released.
    ctrl.pause();
    ctrl.state
        .lock()
        .unwrap()
        .write_outcomes
        .push_back(Err(EgressError::Transport("socket closed".into())));
    assert!(live.try_push(
        TestPacket::new(1, 32),
        PacketMeta::video(false, Some(33_000), 32)
    ));
    ctrl.wait_in_write();

    // While paused, enqueue trailing P2 + stale GOP [K10, P11, A12] + newest GOP [K20, P21, A22].
    assert!(live.try_push(
        TestPacket::new(2, 32),
        PacketMeta::video(false, Some(66_000), 32)
    ));
    assert!(live.try_push(
        TestPacket::new(10, 32),
        PacketMeta::video(true, Some(100_000), 32)
    ));
    assert!(live.try_push(
        TestPacket::new(11, 32),
        PacketMeta::video(false, Some(133_000), 32)
    ));
    assert!(live.try_push(
        TestPacket::new(12, 32),
        PacketMeta::audio(Some(133_000), 32)
    ));
    assert!(live.try_push(
        TestPacket::new(20, 32),
        PacketMeta::video(true, Some(200_000), 32)
    ));
    assert!(live.try_push(
        TestPacket::new(21, 32),
        PacketMeta::video(false, Some(233_000), 32)
    ));
    assert!(live.try_push(
        TestPacket::new(22, 32),
        PacketMeta::audio(Some(233_000), 32)
    ));

    // Unblock failing write -> reconnect alignment MUST skip P2 + GOP 10 and resume at newest GOP [20, 21, 22]!
    ctrl.resume();
    ctrl.wait_delivered_count(4);
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    assert_eq!(live.finish(), StreamStatus::Finished);

    assert_eq!(monitor.reconnect_attempts(), 1);
    assert_eq!(monitor.successful_reconnects(), 1);
    assert_eq!(monitor.dropped_packets(), 4); // P2, K10, P11, A12
    assert_eq!(monitor.sent_packets(), 4); // 0, 20, 21, 22

    let delivered: Vec<(u64, PacketKind, bool)> = ctrl
        .delivered()
        .iter()
        .map(|d| (d.id, d.meta.kind, d.discontinuity))
        .collect();
    assert_eq!(
        delivered,
        vec![
            (0, PacketKind::Video, false),
            (20, PacketKind::Video, true),
            (21, PacketKind::Video, false),
            (22, PacketKind::Audio, false),
        ]
    );
}

#[test]
fn cooperative_control_wakeable_wait_and_separate_op_vs_finish_deadlines() {
    // 1. Standalone EgressControl wait_timeout wakes promptly on cancel.
    {
        let ctrl = EgressControl::new(Duration::from_secs(5), None);
        assert!(!ctrl.is_finish_armed());
        assert_eq!(ctrl.remaining_finish_time(), None);
        assert_eq!(ctrl.remaining_operation_timeout(), Duration::from_secs(5));

        let waiter_ctrl = ctrl.clone();
        let t0 = Instant::now();
        let handle = std::thread::spawn(move || waiter_ctrl.wait_timeout(Duration::from_secs(5)));
        std::thread::sleep(Duration::from_millis(20));
        ctrl.cancel();
        assert_eq!(handle.join().unwrap(), WaitResult::Cancelled);
        assert!(t0.elapsed() < Duration::from_millis(400));
    }

    // 2. Separate network_timeout (5s) vs finish_timeout (60ms): finish clamps effective timeout
    //    and wakes wait_timeout with FinishExpired right when finish expires.
    {
        let ctrl = EgressControl::new(Duration::from_secs(5), None);
        let waiter_ctrl = ctrl.clone();
        let t0 = Instant::now();
        let handle = std::thread::spawn(move || waiter_ctrl.wait_timeout(Duration::from_secs(5)));
        std::thread::sleep(Duration::from_millis(15));
        ctrl.arm_finish(Duration::from_millis(50));
        assert!(ctrl.is_finish_armed());
        assert!(ctrl.remaining_operation_timeout() <= Duration::from_millis(55));
        assert_eq!(handle.join().unwrap(), WaitResult::FinishExpired);
        assert!(ctrl.is_finish_expired());
        assert!(t0.elapsed() < Duration::from_millis(400));
    }
}

#[test]
fn poll_idle_invoked_while_empty_and_handles_transient_and_fatal_errors() {
    // 1. Idle polling runs periodically while queue is empty and recovers on transient error.
    {
        let (sink, ctrl) = ScriptedSink::new();
        ctrl.state
            .lock()
            .unwrap()
            .idle_outcomes
            .push_back(Err(EgressError::Transport(
                "peer closed idle socket".into(),
            )));
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                idle_poll_interval: Some(Duration::from_millis(10)),
                initial_reconnect_backoff: Duration::from_millis(5),
                max_reconnect_attempts: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        wait_for_cond(
            || ctrl.idle_calls.load(Ordering::Acquire) >= 3 && monitor.successful_reconnects() >= 1,
            "poll_idle triggered reconnect and kept polling",
        );
        assert_eq!(monitor.reconnect_attempts(), 1);
        assert_eq!(monitor.successful_reconnects(), 1);

        assert!(live.try_push(TestPacket::new(1, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
        assert_eq!(live.finish(), StreamStatus::Finished);
        assert_eq!(ctrl.delivered().len(), 1);
        assert!(ctrl.delivered()[0].discontinuity);
    }

    // 2. Fatal error returned by `poll_idle` fails immediately with 0 retries.
    {
        let (sink, ctrl) = ScriptedSink::new();
        ctrl.state
            .lock()
            .unwrap()
            .idle_outcomes
            .push_back(Err(EgressError::Fatal("stream key revoked".into())));
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                idle_poll_interval: Some(Duration::from_millis(10)),
                max_reconnect_attempts: Some(5),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        let status = wait_for_status(&monitor, |s| matches!(s, StreamStatus::Failed(_)));
        assert!(matches!(status, StreamStatus::Failed(ref msg) if msg.contains("revoked")));
        assert_eq!(monitor.reconnect_attempts(), 0);
        let _ = live.finish();
    }
}

#[test]
fn bounded_shutdown_detaches_hung_sink_on_finish_cancel_and_drop() {
    struct HungSink {
        release: Arc<(Mutex<bool>, Condvar)>,
        entered: Arc<AtomicBool>,
    }

    impl PacketSink for HungSink {
        type Packet = TestPacket;

        fn connect(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
            Ok(())
        }

        fn write(
            &mut self,
            _packet: Self::Packet,
            _ctx: WriteContext,
            _control: &EgressControl,
        ) -> Result<(), EgressError> {
            // Deliberately ignore `control` to simulate a buggy/hung transport.
            let (lock, cvar) = &*self.release;
            let mut released = lock.lock().unwrap();
            self.entered.store(true, Ordering::Release);
            while !*released {
                released = cvar.wait(released).unwrap();
            }
            Ok(())
        }

        fn finish(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
            Ok(())
        }
    }

    // 1. Bounded `finish()` detaches hung worker instead of hanging forever, and late unblock
    //    cannot overwrite the terminal timeout status.
    {
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let entered = Arc::new(AtomicBool::new(false));
        let mut live = LiveEgress::spawn(
            HungSink {
                release: Arc::clone(&release),
                entered: Arc::clone(&entered),
            },
            EgressOptions {
                finish_timeout: Duration::from_millis(60),
                shutdown_timeout: Duration::from_millis(40),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();
        assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_cond(
            || entered.load(Ordering::Acquire),
            "hung sink entered write",
        );

        let t0 = Instant::now();
        let status = live.finish();
        assert!(
            t0.elapsed() < Duration::from_millis(350),
            "finish() hung past deadline: {:?}",
            t0.elapsed()
        );
        assert!(matches!(status, StreamStatus::Failed(ref m) if m.contains("drain timed out")));
        assert_eq!(monitor.status(), status);

        // Unblock detached thread now; monitor must NOT be overwritten to Finished or Cancelled.
        *release.0.lock().unwrap() = true;
        release.1.notify_all();
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(monitor.status(), status);
    }

    // 2. Bounded `Drop` detaches hung worker within `shutdown_timeout`.
    {
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let entered = Arc::new(AtomicBool::new(false));
        let live = LiveEgress::spawn(
            HungSink {
                release: Arc::clone(&release),
                entered: Arc::clone(&entered),
            },
            EgressOptions {
                shutdown_timeout: Duration::from_millis(50),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();
        assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_cond(
            || entered.load(Ordering::Acquire),
            "hung sink entered write for drop test",
        );

        let t0 = Instant::now();
        drop(live);
        assert!(
            t0.elapsed() < Duration::from_millis(350),
            "Drop hung past shutdown_timeout: {:?}",
            t0.elapsed()
        );
        assert_eq!(monitor.status(), StreamStatus::Cancelled);

        *release.0.lock().unwrap() = true;
        release.1.notify_all();
    }

    // 3. A sink whose `Drop` blocks past `shutdown_timeout` still detaches boundedly instead of
    //    blocking `worker.join()` inside `cancel()` / `Drop`.
    {
        struct BlockingDropSink {
            release_drop: Arc<(Mutex<bool>, Condvar)>,
            drop_entered: Arc<AtomicBool>,
        }
        impl PacketSink for BlockingDropSink {
            type Packet = TestPacket;
            fn connect(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
            fn write(
                &mut self,
                _packet: Self::Packet,
                _ctx: WriteContext,
                _control: &EgressControl,
            ) -> Result<(), EgressError> {
                Ok(())
            }
            fn finish(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
        }
        impl Drop for BlockingDropSink {
            fn drop(&mut self) {
                let (lock, cvar) = &*self.release_drop;
                let mut g = lock.lock().unwrap();
                self.drop_entered.store(true, Ordering::Release);
                while !*g {
                    g = cvar.wait(g).unwrap();
                }
            }
        }

        let release_drop = Arc::new((Mutex::new(false), Condvar::new()));
        let drop_entered = Arc::new(AtomicBool::new(false));
        let mut live = LiveEgress::spawn(
            BlockingDropSink {
                release_drop: Arc::clone(&release_drop),
                drop_entered: Arc::clone(&drop_entered),
            },
            EgressOptions {
                shutdown_timeout: Duration::from_millis(50),
                ..Default::default()
            },
        )
        .unwrap();

        let t0 = Instant::now();
        let status = live.cancel();
        assert!(
            t0.elapsed() < Duration::from_millis(350),
            "cancel() hung inside slow Drop for sink: {:?}",
            t0.elapsed()
        );
        assert_eq!(status, StreamStatus::Cancelled);
        wait_for_cond(
            || drop_entered.load(Ordering::Acquire),
            "detached worker entered sink Drop",
        );

        *release_drop.0.lock().unwrap() = true;
        release_drop.1.notify_all();
    }

    // 4. Deterministic finish timeout: a sink whose `finish()` returns `Ok(())` AFTER
    //    `finish_timeout` expires MUST deterministically report timeout failure, never `Finished` or `Cancelled`.
    {
        struct SlowFinishSink;
        impl PacketSink for SlowFinishSink {
            type Packet = TestPacket;
            fn connect(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
            fn write(
                &mut self,
                _packet: Self::Packet,
                _ctx: WriteContext,
                _control: &EgressControl,
            ) -> Result<(), EgressError> {
                Ok(())
            }
            fn finish(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
                std::thread::sleep(Duration::from_millis(90));
                Ok(())
            }
        }

        let mut live = LiveEgress::spawn(
            SlowFinishSink,
            EgressOptions {
                finish_timeout: Duration::from_millis(40),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();
        assert!(live.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
        wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

        let status = live.finish();
        assert!(
            matches!(status, StreamStatus::Failed(ref m) if m.contains("drain timed out")),
            "expected deterministic drain timeout failure, got {status:?}"
        );
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            monitor.status(),
            status,
            "late sink finish must not overwrite terminal timeout status"
        );
    }

    // 5. `sink.finish()` returns `Ok(())` immediately, then `Drop for S` blocks past
    //    `finish_timeout`: `live.finish()` MUST deterministically report timeout, never `Finished`.
    {
        struct FastFinishSlowDropSink {
            release_drop: Arc<(Mutex<bool>, Condvar)>,
            drop_entered: Arc<AtomicBool>,
        }
        impl PacketSink for FastFinishSlowDropSink {
            type Packet = TestPacket;
            fn connect(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
            fn write(
                &mut self,
                _packet: Self::Packet,
                _ctx: WriteContext,
                _control: &EgressControl,
            ) -> Result<(), EgressError> {
                Ok(())
            }
            fn finish(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
        }
        impl Drop for FastFinishSlowDropSink {
            fn drop(&mut self) {
                let (lock, cvar) = &*self.release_drop;
                let mut g = lock.lock().unwrap();
                self.drop_entered.store(true, Ordering::Release);
                while !*g {
                    g = cvar.wait(g).unwrap();
                }
            }
        }

        let release_drop = Arc::new((Mutex::new(false), Condvar::new()));
        let drop_entered = Arc::new(AtomicBool::new(false));
        let mut live = LiveEgress::spawn(
            FastFinishSlowDropSink {
                release_drop: Arc::clone(&release_drop),
                drop_entered: Arc::clone(&drop_entered),
            },
            EgressOptions {
                finish_timeout: Duration::from_millis(50),
                ..Default::default()
            },
        )
        .unwrap();
        let monitor = live.monitor();

        let t0 = Instant::now();
        let status = live.finish();
        assert!(
            t0.elapsed() < Duration::from_millis(350),
            "finish() hung in Drop for sink: {:?}",
            t0.elapsed()
        );
        assert!(
            matches!(status, StreamStatus::Failed(ref m) if m.contains("drain timed out")),
            "hanging Drop for sink after Ok finish must time out, got {status:?}"
        );
        wait_for_cond(
            || drop_entered.load(Ordering::Acquire),
            "worker entered sink Drop",
        );

        *release_drop.0.lock().unwrap() = true;
        release_drop.1.notify_all();
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(monitor.status(), status);
    }

    // 6. Queued packet whose `Drop` blocks past `shutdown_timeout` MUST NOT block controller
    //    `cancel()` synchronously on the calling thread.
    {
        struct BlockingDropPacket {
            release: Arc<(Mutex<bool>, Condvar)>,
            drop_entered: Arc<AtomicBool>,
        }
        impl Drop for BlockingDropPacket {
            fn drop(&mut self) {
                let (lock, cvar) = &*self.release;
                let mut g = lock.lock().unwrap();
                self.drop_entered.store(true, Ordering::Release);
                while !*g {
                    g = cvar.wait(g).unwrap();
                }
            }
        }
        struct PauseOnceSink {
            paused: Arc<(Mutex<bool>, Condvar)>,
            in_write: Arc<AtomicBool>,
        }
        impl PacketSink for PauseOnceSink {
            type Packet = BlockingDropPacket;
            fn connect(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
            fn write(
                &mut self,
                packet: Self::Packet,
                _ctx: WriteContext,
                control: &EgressControl,
            ) -> Result<(), EgressError> {
                let (lock, cvar) = &*self.paused;
                let mut g = lock.lock().unwrap();
                while *g {
                    self.in_write.store(true, Ordering::Release);
                    if control.is_cancelled() {
                        std::mem::forget(packet);
                        return Err(EgressError::Cancelled);
                    }
                    let (next, _) = cvar.wait_timeout(g, Duration::from_millis(5)).unwrap();
                    g = next;
                }
                std::mem::forget(packet);
                Ok(())
            }
            fn finish(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
        }

        let paused = Arc::new((Mutex::new(true), Condvar::new()));
        let in_write = Arc::new(AtomicBool::new(false));
        let release_pkt_drop = Arc::new((Mutex::new(false), Condvar::new()));
        let pkt_drop_entered = Arc::new(AtomicBool::new(false));
        let mut live = LiveEgress::spawn(
            PauseOnceSink {
                paused: Arc::clone(&paused),
                in_write: Arc::clone(&in_write),
            },
            EgressOptions {
                shutdown_timeout: Duration::from_millis(50),
                max_queue_age: None,
                ..Default::default()
            },
        )
        .unwrap();

        // Packet 0 enters paused write; Packet 1 sits in the queue with a blocking Drop.
        assert!(live.try_push(
            BlockingDropPacket {
                release: Arc::clone(&release_pkt_drop),
                drop_entered: Arc::new(AtomicBool::new(false)),
            },
            PacketMeta::video(true, Some(0), 16),
        ));
        wait_for_cond(|| in_write.load(Ordering::Acquire), "entered paused write");
        assert!(live.try_push(
            BlockingDropPacket {
                release: Arc::clone(&release_pkt_drop),
                drop_entered: Arc::clone(&pkt_drop_entered),
            },
            PacketMeta::video(false, Some(33_000), 16),
        ));

        let t0 = Instant::now();
        let status = live.cancel();
        assert!(
            t0.elapsed() < Duration::from_millis(350),
            "cancel() blocked synchronously on queued packet Drop: {:?}",
            t0.elapsed()
        );
        assert_eq!(status, StreamStatus::Cancelled);
        wait_for_cond(
            || pkt_drop_entered.load(Ordering::Acquire),
            "worker dropped queued packet",
        );

        *release_pkt_drop.0.lock().unwrap() = true;
        release_pkt_drop.1.notify_all();
    }
}

#[test]
fn producer_drop_invalidates_gop_and_signals_discontinuity() {
    let (sink, ctrl) = ScriptedSink::new();
    let mut live = LiveEgress::spawn(
        sink,
        EgressOptions {
            max_queue_age: None,
            ..Default::default()
        },
    )
    .unwrap();
    let sender = live.sender();
    let monitor = live.monitor();

    assert!(sender.try_push(TestPacket::new(0, 32), PacketMeta::video(true, Some(0), 32)));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

    // Simulate producer failing to clone/share video packet 1 before push.
    sender.record_producer_drop(PacketKind::Video);
    assert_eq!(monitor.dropped_packets(), 1);
    assert!(matches!(
        monitor.status(),
        StreamStatus::Degraded { dropped_packets: 1 }
    ));

    // Dependent delta frame 2 MUST be gated so we never deliver a torn GOP.
    assert!(!sender.try_push(
        TestPacket::new(2, 32),
        PacketMeta::video(false, Some(33_000), 32)
    ));
    // Next video IDR 3 recovers cleanly with `discontinuity == true`.
    assert!(sender.try_push(
        TestPacket::new(3, 32),
        PacketMeta::video(true, Some(66_000), 32)
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    assert_eq!(live.finish(), StreamStatus::Finished);

    let delivered: Vec<(u64, bool)> = ctrl
        .delivered()
        .iter()
        .map(|d| (d.id, d.discontinuity))
        .collect();
    assert_eq!(delivered, vec![(0, false), (3, true)]);
}

#[test]
fn decoupled_sender_and_session_generation_monitor_isolation() {
    let shared_monitor = StreamMonitor::new();

    // Session 1 binds to `shared_monitor` (generation 1) and stalls mid-write.
    let (sink1, ctrl1) = ScriptedSink::new();
    let mut live1 = LiveEgress::spawn_with_monitor(
        sink1,
        EgressOptions {
            max_queue_packets: 2,
            max_queue_age: None,
            ..Default::default()
        },
        shared_monitor.clone(),
    )
    .unwrap();
    assert_eq!(shared_monitor.generation(), 1);
    let mut producer_sender: EgressSender<TestPacket> = live1.sender();

    ctrl1.pause();
    assert!(producer_sender.try_push(
        TestPacket::new(100, 32),
        PacketMeta::video(true, Some(0), 32)
    ));
    ctrl1.wait_in_write();

    // Producer dynamically swaps to Session 2 bound to the SAME `shared_monitor` (generation 2)
    // BEFORE retiring Session 1 finishes!
    let (sink2, ctrl2) = ScriptedSink::new();
    let mut live2 =
        LiveEgress::spawn_with_monitor(sink2, EgressOptions::default(), shared_monitor.clone())
            .unwrap();
    assert_eq!(shared_monitor.generation(), 2);
    producer_sender = live2.sender();

    assert!(producer_sender.try_push(
        TestPacket::new(200, 32),
        PacketMeta::video(true, Some(0), 32)
    ));
    assert!(producer_sender.try_push(
        TestPacket::new(201, 32),
        PacketMeta::video(false, Some(33_000), 32)
    ));
    wait_for_status(&shared_monitor, |s| matches!(s, StreamStatus::Live));
    ctrl2.wait_delivered_count(2);
    assert_eq!(shared_monitor.sent_packets(), 2);
    assert_eq!(shared_monitor.dropped_packets(), 0);

    // Retiring Session 1 now overflows, resumes, and fails/finishes: MUST NOT clobber Session 2's monitor!
    assert!(live1.try_push(
        TestPacket::new(101, 32),
        PacketMeta::video(false, Some(33_000), 32)
    ));
    assert!(live1.try_push(
        TestPacket::new(102, 32),
        PacketMeta::video(false, Some(66_000), 32)
    ));
    assert!(!live1.try_push(
        TestPacket::new(103, 32),
        PacketMeta::video(false, Some(99_000), 32)
    ));
    ctrl1.state.lock().unwrap().finish_outcome =
        Some(Err(EgressError::Fatal("old session error".into())));
    ctrl1.resume();
    let s1_final = live1.finish();
    assert!(matches!(s1_final, StreamStatus::Failed(_)));

    // Shared monitor MUST still cleanly reflect Session 2!
    assert_eq!(shared_monitor.generation(), 2);
    assert_eq!(shared_monitor.status(), StreamStatus::Live);
    assert_eq!(shared_monitor.sent_packets(), 2);
    assert_eq!(shared_monitor.dropped_packets(), 0);

    assert_eq!(live2.finish(), StreamStatus::Finished);
    assert_eq!(shared_monitor.status(), StreamStatus::Finished);
    assert_eq!(shared_monitor.queue_depth(), 0);
}

#[test]
fn audio_ahead_rejected_idr_gates_dependent_p_frame() {
    let mut q = QueueState::new(16, 16 * 1024, Some(Duration::from_millis(100)), true);
    let t0 = Instant::now();

    // Established video stream up to 967 ms (already delivered so queue is empty),
    // then audio advances watermark to 1,115 ms while `awaiting_keyframe` is false.
    assert!(
        q.try_push(1, PacketMeta::video(true, Some(900_000), 32), t0)
            .accepted
    );
    assert!(
        q.try_push(2, PacketMeta::video(false, Some(967_000), 32), t0)
            .accepted
    );
    assert!(q.pop_next(t0).0.is_some());
    assert!(q.pop_next(t0).0.is_some());
    assert!(
        q.try_push(3, PacketMeta::audio(Some(1_115_000), 16), t0)
            .accepted
    );
    assert!(!q.awaiting_keyframe);

    // Next GOP's IDR at 1,000 ms is expired against watermark 1,115 ms (> 100 ms), and is
    // NOT strictly behind `max_video_pts_us` (967 ms) -> must reject AND arm keyframe gating.
    let idr_rep = q.try_push(4, PacketMeta::video(true, Some(1_000_000), 32), t0);
    assert!(!idr_rep.accepted);
    assert!(q.awaiting_keyframe);

    // Its dependent P-frame at 1,033 ms (within 100 ms of 1,115 ms!) MUST be rejected.
    let p_rep = q.try_push(5, PacketMeta::video(false, Some(1_033_000), 32), t0);
    assert!(!p_rep.accepted);
    assert!(q.awaiting_keyframe);

    // A fresh IDR at 1,100 ms restores video cleanly with discontinuity signaled.
    let fresh_rep = q.try_push(6, PacketMeta::video(true, Some(1_100_000), 32), t0);
    assert!(fresh_rep.accepted);
    assert!(!q.awaiting_keyframe);
    let back = q.items.back().unwrap();
    assert_eq!(back.packet, 6);
    assert!(back.discontinuity);
}

#[test]
fn retry_budget_does_not_reset_while_degraded_after_lagging_audio_drop() {
    let (sink, ctrl) = ScriptedSink::new();
    let live = LiveEgress::spawn(
        sink,
        EgressOptions {
            max_queue_packets: 16,
            max_queue_age: Some(Duration::from_millis(100)),
            max_reconnect_attempts: Some(1),
            initial_reconnect_backoff: Duration::from_millis(5),
            max_reconnect_backoff: Duration::from_millis(10),
            sustained_live_reset: Duration::from_millis(40),
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();

    // Establish Live and spend the single retry attempt.
    assert!(live.try_push(
        TestPacket::new(1, 32),
        PacketMeta::video(true, Some(500_000), 32)
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

    ctrl.state
        .lock()
        .unwrap()
        .write_outcomes
        .push_back(Err(EgressError::Transport("first drop".into())));
    assert!(live.try_push(
        TestPacket::new(2, 32),
        PacketMeta::video(false, Some(533_000), 32)
    ));
    wait_for_cond(
        || monitor.successful_reconnects() >= 1,
        "first reconnect succeeded",
    );

    // Deliver fresh IDR so stream enters Live after reconnect, then drop a lagging audio packet
    // to enter Degraded without gating subsequent video P-frames.
    assert!(live.try_push(
        TestPacket::new(3, 32),
        PacketMeta::video(true, Some(1_000_000), 32)
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    assert!(!live.try_push(TestPacket::new(4, 16), PacketMeta::audio(Some(800_000), 16)));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Degraded { .. }));

    // Stream P-frames continuously across > sustained_live_reset while remaining Degraded.
    for i in 0..5i64 {
        assert!(live.try_push(
            TestPacket::new(10 + i as u64, 32),
            PacketMeta::video(false, Some(1_033_000 + i * 33_000), 32)
        ));
        std::thread::sleep(Duration::from_millis(15));
    }
    ctrl.wait_delivered_count(7);
    assert!(matches!(monitor.status(), StreamStatus::Degraded { .. }));

    // Next transport error MUST fail immediately (retry budget must NOT have reset while Degraded).
    ctrl.state
        .lock()
        .unwrap()
        .write_outcomes
        .push_back(Err(EgressError::Transport(
            "second drop while degraded".into(),
        )));
    assert!(live.try_push(
        TestPacket::new(99, 32),
        PacketMeta::video(false, Some(1_250_000), 32)
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Failed(_)));
    assert_eq!(monitor.reconnect_attempts(), 1);
}
