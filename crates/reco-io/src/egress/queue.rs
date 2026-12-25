//! Freshness-aware bounded GOP packet queue with outside-lock drop discipline.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Stream classification used by the egress queue for GOP alignment and recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketKind {
    /// Video packet; `independently_decodable == true` marks an IDR/keyframe GOP boundary.
    Video,
    /// Audio packet retained alongside its GOP and gated while awaiting a video keyframe.
    Audio,
    /// Non-audio/non-video sideband or metadata packet delivered in stream order.
    Data,
}

/// Lightweight transport-agnostic queue metadata supplied with each pushed packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketMeta {
    /// Stream kind (video, audio, or sideband data).
    pub kind: PacketKind,
    /// `true` when this packet starts an independently decodable access unit (e.g. a video IDR).
    pub independently_decodable: bool,
    /// Media presentation timestamp in microseconds, if known.
    pub pts_us: Option<i64>,
    /// Payload size in bytes enforced against [`EgressOptions::max_queue_bytes`](super::EgressOptions::max_queue_bytes).
    pub byte_len: usize,
}

impl PacketMeta {
    /// Convenience constructor for a video packet.
    pub const fn video(
        independently_decodable: bool,
        pts_us: Option<i64>,
        byte_len: usize,
    ) -> Self {
        Self {
            kind: PacketKind::Video,
            independently_decodable,
            pts_us,
            byte_len,
        }
    }

    /// Convenience constructor for an audio packet.
    pub const fn audio(pts_us: Option<i64>, byte_len: usize) -> Self {
        Self {
            kind: PacketKind::Audio,
            independently_decodable: true,
            pts_us,
            byte_len,
        }
    }

    /// Convenience constructor for a sideband/metadata packet.
    pub const fn data(pts_us: Option<i64>, byte_len: usize) -> Self {
        Self {
            kind: PacketKind::Data,
            independently_decodable: true,
            pts_us,
            byte_len,
        }
    }

    /// Returns `true` when this packet is an independently decodable video keyframe (GOP start).
    pub const fn is_video_keyframe(&self) -> bool {
        matches!(self.kind, PacketKind::Video) && self.independently_decodable
    }
}

/// Delivery metadata passed into [`PacketSink::write`](super::PacketSink::write).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteContext {
    /// Queue metadata supplied when the packet was pushed.
    pub meta: PacketMeta,
    /// `true` on the first packet delivered after a drop/eviction gap or transport reconnect.
    pub discontinuity: bool,
    /// Wall-clock time this packet spent buffered in the egress queue before delivery.
    pub queue_age: Duration,
}

/// Internal queued packet entry carrying recovery generation and discontinuity state.
pub(crate) struct QueuedPacket<P> {
    pub(crate) packet: P,
    pub(crate) meta: PacketMeta,
    pub(crate) enqueued_at: Instant,
    /// Queue `recovery_generation` at the moment this packet was admitted (or stamped as a
    /// clean post-eviction/reconnect resume keyframe).
    pub(crate) generation: u64,
    /// `true` if a discontinuity occurred immediately before this packet.
    pub(crate) discontinuity: bool,
}

/// Outcome of attempting to push a packet into [`QueueState`].
pub(crate) struct PushReport<P> {
    pub(crate) accepted: bool,
    pub(crate) dropped_count: u64,
    /// Evicted or rejected packets to be dropped **after** releasing the queue mutex.
    pub(crate) evicted: Vec<P>,
}

/// Outcome of draining stale packets or aligning after a reconnect.
pub(crate) struct EvictReport<P> {
    pub(crate) dropped_count: u64,
    /// Evicted packets to be dropped **after** releasing the queue mutex.
    pub(crate) evicted: Vec<P>,
}

/// Bounded freshness-aware GOP queue state guarded by a mutex inside `SharedQueue`.
///
/// Every method that discards packets returns them to the caller in a `Vec<P>` rather
/// than dropping `P` in place, guaranteeing generic packet destructors never execute
/// while the queue lock is held.
pub(crate) struct QueueState<P> {
    pub(crate) items: VecDeque<QueuedPacket<P>>,
    queued_bytes: usize,
    max_packets: usize,
    max_bytes: usize,
    max_age: Option<Duration>,
    require_initial_keyframe: bool,
    /// Maximum media PTS observed in the current stream segment for monotonic age enforcement
    /// even when interleaved audio/video timestamps arrive out of order.
    max_media_pts_us: Option<i64>,
    /// Maximum admitted video PTS observed in the current stream segment, used to distinguish
    /// an obsolete out-of-order video IDR from a missing new GOP boundary.
    max_video_pts_us: Option<i64>,
    /// True once any video packet has been observed (or `require_initial_keyframe` is set).
    pub(crate) video_stream: bool,
    /// True once at least one packet has been accepted into the stream (used to avoid
    /// flagging the very first initial IDR as a mid-stream discontinuity).
    stream_started: bool,
    /// True when non-keyframe packets must be rejected until a fresh video keyframe arrives.
    pub(crate) awaiting_keyframe: bool,
    /// True when the next accepted packet at the tail must carry `discontinuity = true`.
    pending_discontinuity: bool,
    /// Monotonically incremented on every drop, eviction, or reconnect resync so an
    /// older in-flight keyframe cannot falsely clear `Degraded -> Live`.
    pub(crate) recovery_generation: u64,
    pub(crate) flush_requested: bool,
    pub(crate) eof: bool,
    pub(crate) closed: bool,
    pub(crate) worker_exited: bool,
}

impl<P> QueueState<P> {
    pub(crate) fn new(
        max_packets: usize,
        max_bytes: usize,
        max_age: Option<Duration>,
        require_initial_keyframe: bool,
    ) -> Self {
        let max_packets = max_packets.max(1);
        let max_bytes = max_bytes.max(1);
        Self {
            items: VecDeque::with_capacity(max_packets.min(1024)),
            queued_bytes: 0,
            max_packets,
            max_bytes,
            max_age,
            require_initial_keyframe,
            max_media_pts_us: None,
            max_video_pts_us: None,
            video_stream: require_initial_keyframe,
            stream_started: false,
            awaiting_keyframe: require_initial_keyframe,
            pending_discontinuity: false,
            recovery_generation: 0,
            flush_requested: false,
            eof: false,
            closed: false,
            worker_exited: false,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    fn note_media_pts(&mut self, pts_us: Option<i64>) {
        if let Some(pts) = pts_us {
            self.max_media_pts_us = Some(self.max_media_pts_us.map_or(pts, |prev| prev.max(pts)));
        }
    }

    fn is_pts_expired(&self, pts_us: Option<i64>, reference_pts_us: Option<i64>) -> bool {
        let (Some(max_age), Some(reference), Some(pts)) = (self.max_age, reference_pts_us, pts_us)
        else {
            return false;
        };
        let max_age_us = max_age.as_micros().min(i64::MAX as u128) as i64;
        reference
            .checked_sub(pts)
            .is_some_and(|span| span > max_age_us)
    }

    fn is_expired(
        &self,
        item: &QueuedPacket<P>,
        now: Instant,
        reference_pts_us: Option<i64>,
    ) -> bool {
        let Some(max_age) = self.max_age else {
            return false;
        };
        if now.saturating_duration_since(item.enqueued_at) > max_age {
            return true;
        }
        self.is_pts_expired(item.meta.pts_us, reference_pts_us)
    }

    fn pop_front_raw(&mut self) -> Option<QueuedPacket<P>> {
        let item = self.items.pop_front()?;
        self.queued_bytes = self.queued_bytes.saturating_sub(item.meta.byte_len);
        Some(item)
    }

    fn evict_front_n(&mut self, count: usize, evicted: &mut Vec<P>) -> u64 {
        let mut dropped = 0u64;
        for _ in 0..count {
            if let Some(item) = self.pop_front_raw() {
                evicted.push(item.packet);
                dropped += 1;
            }
        }
        if dropped > 0 {
            self.recovery_generation = self.recovery_generation.saturating_add(1);
            if let Some(front) = self.items.front_mut() {
                front.discontinuity = true;
            } else if self.stream_started {
                self.pending_discontinuity = true;
            }
        }
        dropped
    }

    /// Evict expired front GOPs according to `max_age` (both wall-clock queue age and
    /// media PTS span behind `reference_pts_us`).
    pub(crate) fn evict_expired(
        &mut self,
        now: Instant,
        incoming_pts_us: Option<i64>,
    ) -> EvictReport<P> {
        let mut evicted = Vec::new();
        if self.max_age.is_none() || self.items.is_empty() {
            return EvictReport {
                dropped_count: 0,
                evicted,
            };
        }

        let reference_pts_us = match (self.max_media_pts_us, incoming_pts_us) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let front_expired = self
            .items
            .front()
            .is_some_and(|front| self.is_expired(front, now, reference_pts_us));
        if !front_expired {
            return EvictReport {
                dropped_count: 0,
                evicted,
            };
        }

        // Advance to the earliest fresh GOP start (or earliest fresh packet for non-video streams)
        // so we never leave a torn GOP behind after expiring an older keyframe.
        let keep_idx = if self.video_stream {
            self.items.iter().position(|item| {
                item.meta.is_video_keyframe() && !self.is_expired(item, now, reference_pts_us)
            })
        } else {
            self.items
                .iter()
                .position(|item| !self.is_expired(item, now, reference_pts_us))
        };

        let dropped_count = match keep_idx {
            Some(idx) => self.evict_front_n(idx, &mut evicted),
            None => {
                let all = self.items.len();
                let d = self.evict_front_n(all, &mut evicted);
                if self.video_stream {
                    self.awaiting_keyframe = true;
                }
                d
            }
        };

        EvictReport {
            dropped_count,
            evicted,
        }
    }

    /// Record a producer-side packet drop (for example, when cloning/sharing an encoded
    /// packet failed before enqueueing).
    ///
    /// For video packets, arms keyframe gating and discontinuity signaling so subsequent
    /// dependent delta frames can never form a torn GOP.
    pub(crate) fn record_producer_drop(&mut self, kind: PacketKind) -> bool {
        if self.closed || self.eof {
            return false;
        }
        self.recovery_generation = self.recovery_generation.saturating_add(1);
        if self.stream_started {
            self.pending_discontinuity = true;
        }
        if matches!(kind, PacketKind::Video) {
            self.video_stream = true;
            self.awaiting_keyframe = true;
        }
        true
    }

    /// Push a packet into the bounded freshness-aware queue without dropping any `P` under lock.
    ///
    /// Rules:
    /// 1. A single packet with `meta.byte_len > max_bytes` can never fit and is rejected
    ///    deterministically (never panics or livelocks), setting `awaiting_keyframe = true`
    ///    if it is a video packet.
    /// 2. Expired front GOPs (`max_age`) are evicted before admitting `packet`, and lagging
    ///    non-video packets (`Audio`/`Data`) whose `pts_us` already lags `max_media_pts_us`
    ///    by more than `max_age` are dropped without breaking video GOP dependencies.
    /// 3. Fresh video keyframes are never dropped in favor of stale backlog: on overflow,
    ///    stale queued GOPs are evicted so the stream snaps straight to the fresh keyframe.
    /// 4. On non-keyframe overflow, the queue snaps straight to the **newest** complete
    ///    queued video GOP (preserving its audio); if only a single GOP occupies the queue,
    ///    the incoming tail packet is rejected and `awaiting_keyframe` is armed so no torn
    ///    GOP with missing P-frames is ever delivered.
    pub(crate) fn try_push(&mut self, packet: P, meta: PacketMeta, now: Instant) -> PushReport<P> {
        let mut evicted = Vec::new();
        if self.closed || self.eof {
            evicted.push(packet);
            return PushReport {
                accepted: false,
                dropped_count: 0,
                evicted,
            };
        }

        if matches!(meta.kind, PacketKind::Video) {
            self.video_stream = true;
        }

        let mut dropped_count = 0u64;

        // First evict expired front GOPs against `now` and max observed media PTS.
        let exp = self.evict_expired(now, meta.pts_us);
        dropped_count += exp.dropped_count;
        evicted.extend(exp.evicted);

        // Reject stale out-of-order arrivals (both video and non-video) that already lag
        // `max_media_pts_us` by more than `max_age`.
        // - Non-video packets bump `recovery_generation` and arm discontinuity without
        //   forcing `awaiting_keyframe` so video GOPs stay intact.
        // - Obsolete out-of-order video IDRs (strictly behind admitted video progress) are
        //   rejected without disrupting the newer live video stream.
        // - Any other rejected video packet (including a missing new GOP boundary when audio
        //   ran ahead of video, or stale P-frames) arms `awaiting_keyframe` so no torn GOP forms.
        if self.is_pts_expired(meta.pts_us, self.max_media_pts_us) {
            evicted.push(packet);
            dropped_count += 1;
            self.recovery_generation = self.recovery_generation.saturating_add(1);
            if self.stream_started {
                self.pending_discontinuity = true;
            }
            let is_obsolete_video_idr = meta.is_video_keyframe()
                && matches!(
                    (meta.pts_us, self.max_video_pts_us),
                    (Some(pts), Some(max_video)) if pts < max_video
                );
            if matches!(meta.kind, PacketKind::Video) && !is_obsolete_video_idr {
                self.awaiting_keyframe = true;
            }
            return PushReport {
                accepted: false,
                dropped_count,
                evicted,
            };
        }

        // Deterministic rule for a single packet exceeding the entire queue byte budget:
        // reject it immediately without destroying earlier intact GOPs.
        if meta.byte_len > self.max_bytes {
            evicted.push(packet);
            dropped_count += 1;
            self.recovery_generation = self.recovery_generation.saturating_add(1);
            if self.stream_started {
                self.pending_discontinuity = true;
            }
            if matches!(meta.kind, PacketKind::Video) || self.require_initial_keyframe {
                self.awaiting_keyframe = true;
            }
            return PushReport {
                accepted: false,
                dropped_count,
                evicted,
            };
        }

        let is_video_key = meta.is_video_keyframe();

        if self.awaiting_keyframe {
            if !is_video_key {
                evicted.push(packet);
                dropped_count += 1;
                self.recovery_generation = self.recovery_generation.saturating_add(1);
                if self.stream_started {
                    self.pending_discontinuity = true;
                }
                return PushReport {
                    accepted: false,
                    dropped_count,
                    evicted,
                };
            }
            // Fresh video keyframe arrived while recovering: if full, jump straight to it.
            if !self.fits(meta.byte_len) {
                let all = self.items.len();
                dropped_count += self.evict_front_n(all, &mut evicted);
            }
            self.awaiting_keyframe = false;
            self.push_admitted(packet, meta, now);
            return PushReport {
                accepted: true,
                dropped_count,
                evicted,
            };
        }

        // Normal admission: check whether packet already fits.
        if self.fits(meta.byte_len) {
            self.push_admitted(packet, meta, now);
            return PushReport {
                accepted: true,
                dropped_count,
                evicted,
            };
        }

        // Queue is over packet or byte budget.
        if is_video_key {
            // Fresh IDR on overflow: evict stale queued backlog and jump directly to this IDR.
            let all = self.items.len();
            dropped_count += self.evict_front_n(all, &mut evicted);
            self.push_admitted(packet, meta, now);
            return PushReport {
                accepted: true,
                dropped_count,
                evicted,
            };
        }

        // Non-keyframe overflow: snap straight to the newest queued video keyframe so we
        // discard all stale earlier GOPs and keep only the newest complete GOP + its audio.
        if self.video_stream
            && let Some(newest_kf_idx) = self
                .items
                .iter()
                .rposition(|item| item.meta.is_video_keyframe())
                .filter(|&idx| idx > 0)
        {
            dropped_count += self.evict_front_n(newest_kf_idx, &mut evicted);
        }

        if self.fits(meta.byte_len) {
            self.push_admitted(packet, meta, now);
            return PushReport {
                accepted: true,
                dropped_count,
                evicted,
            };
        }

        // For non-video streams (e.g. audio-only with independently decodable packets),
        // evict oldest front packets instead of wedging on `awaiting_keyframe`.
        if !self.video_stream && meta.independently_decodable {
            while !self.fits(meta.byte_len) && !self.items.is_empty() {
                dropped_count += self.evict_front_n(1, &mut evicted);
            }
            if self.fits(meta.byte_len) {
                self.push_admitted(packet, meta, now);
                return PushReport {
                    accepted: true,
                    dropped_count,
                    evicted,
                };
            }
        }

        // Only one incomplete/current GOP fits in the queue: keep its intact prefix and
        // reject the incoming tail packet, gating subsequent non-keyframes until a fresh IDR.
        evicted.push(packet);
        dropped_count += 1;
        self.recovery_generation = self.recovery_generation.saturating_add(1);
        self.awaiting_keyframe = true;
        if self.stream_started {
            self.pending_discontinuity = true;
        }
        PushReport {
            accepted: false,
            dropped_count,
            evicted,
        }
    }

    fn fits(&self, incoming_bytes: usize) -> bool {
        self.items.len() < self.max_packets
            && self.queued_bytes.saturating_add(incoming_bytes) <= self.max_bytes
    }

    fn push_admitted(&mut self, packet: P, meta: PacketMeta, now: Instant) {
        let discontinuity = std::mem::take(&mut self.pending_discontinuity);
        self.stream_started = true;
        self.note_media_pts(meta.pts_us);
        if matches!(meta.kind, PacketKind::Video)
            && let Some(pts) = meta.pts_us
        {
            self.max_video_pts_us = Some(self.max_video_pts_us.map_or(pts, |prev| prev.max(pts)));
        }
        self.queued_bytes = self.queued_bytes.saturating_add(meta.byte_len);
        self.items.push_back(QueuedPacket {
            packet,
            meta,
            enqueued_at: now,
            generation: self.recovery_generation,
            discontinuity,
        });
    }

    /// Pop the next non-expired packet for delivery, returning any expired front packets
    /// to be dropped outside the queue mutex.
    pub(crate) fn pop_next(&mut self, now: Instant) -> (Option<QueuedPacket<P>>, EvictReport<P>) {
        let exp = self.evict_expired(now, None);
        let next = self.pop_front_raw();
        (next, exp)
    }

    /// Align queued packets after a transport error / before reconnect so delivery resumes
    /// at the newest complete independently-decodable GOP within budget (preserving its audio),
    /// or awaits the next keyframe if none is queued.
    pub(crate) fn align_after_reconnect(&mut self, now: Instant) -> EvictReport<P> {
        let mut evicted = Vec::new();
        let exp = self.evict_expired(now, None);
        let mut dropped_count = exp.dropped_count;
        evicted.extend(exp.evicted);

        // Always advance recovery generation on reconnect so any stale in-flight keyframe
        // cannot falsely clear Degraded.
        self.recovery_generation = self.recovery_generation.saturating_add(1);

        if self.video_stream {
            // Jump to the NEWEST queued video keyframe so we resume live rather than
            // transmitting stale backlog accumulated during reconnect.
            if let Some(last_kf_idx) = self
                .items
                .iter()
                .rposition(|item| item.meta.is_video_keyframe())
            {
                if last_kf_idx > 0 {
                    dropped_count += self.evict_front_n(last_kf_idx, &mut evicted);
                }
                if let Some(front) = self.items.front_mut() {
                    front.discontinuity = true;
                    // If no tail drop occurred after this GOP, delivering it cleanly
                    // completes reconnect recovery. Preserve `awaiting_keyframe` when
                    // a tail overflow already happened after this GOP.
                    if !self.awaiting_keyframe {
                        front.generation = self.recovery_generation;
                    }
                }
            } else {
                let all = self.items.len();
                if all > 0 {
                    dropped_count += self.evict_front_n(all, &mut evicted);
                }
                self.awaiting_keyframe = true;
                self.pending_discontinuity = true;
            }
        } else if let Some(front) = self.items.front_mut() {
            front.discontinuity = true;
            if !self.awaiting_keyframe {
                front.generation = self.recovery_generation;
            }
        } else {
            self.pending_discontinuity = true;
        }

        // Recompute media/video PTS watermarks from surviving queued packets so post-reconnect
        // timestamp rebases start cleanly.
        self.max_media_pts_us = self.items.iter().filter_map(|item| item.meta.pts_us).max();
        self.max_video_pts_us = self
            .items
            .iter()
            .filter(|item| matches!(item.meta.kind, PacketKind::Video))
            .filter_map(|item| item.meta.pts_us)
            .max();

        EvictReport {
            dropped_count,
            evicted,
        }
    }

    /// Close the queue and take all remaining packets to drop outside the lock.
    pub(crate) fn close_and_take(&mut self) -> Vec<P> {
        self.closed = true;
        self.queued_bytes = 0;
        self.items.drain(..).map(|item| item.packet).collect()
    }
}
