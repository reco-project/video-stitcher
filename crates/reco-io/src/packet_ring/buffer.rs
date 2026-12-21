//! Pure, byte-accounted dual-cursor ring buffer and sparse closed-GOP skip planner.

use std::collections::VecDeque;

/// Identifies which independent cursor of a [`PacketRing`] is operating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CursorRole {
    Analysis,
    Render,
}

/// One entry stored in a [`PacketRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RingItem<P> {
    /// Compressed video packet belonging to segment `segment`.
    Packet {
        segment: usize,
        packet: P,
        bytes: usize,
        /// Verified 0-based ordinal in `segment`'s complete non-discarding zero-delay index.
        indexed_local: Option<u64>,
    },
    /// Logical end-of-stream marker for segment `segment` so decoders drain cleanly
    /// before switching to `segment + 1`.
    SegmentEnd { segment: usize },
}

impl<P> RingItem<P> {
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Packet { bytes, .. } => *bytes,
            Self::SegmentEnd { .. } => 0,
        }
    }
}

/// Pure, byte-accounted dual-cursor ring buffer for compressed packets.
///
/// Maintains `base_seq == analysis_seq.min(render_seq)` and evicts entries
/// strictly behind both cursors so `retained_bytes` tracks the live window exactly.
pub(crate) struct PacketRing<P> {
    entries: VecDeque<RingItem<P>>,
    base_seq: u64,
    analysis_seq: u64,
    render_seq: u64,
    retained_bytes: usize,
    peak_bytes: usize,
}

impl<P> PacketRing<P> {
    pub(crate) fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            base_seq: 0,
            analysis_seq: 0,
            render_seq: 0,
            retained_bytes: 0,
            peak_bytes: 0,
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    pub(crate) fn seq(&self, role: CursorRole) -> u64 {
        match role {
            CursorRole::Analysis => self.analysis_seq,
            CursorRole::Render => self.render_seq,
        }
    }

    #[cfg(test)]
    pub(crate) fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn push_packet(
        &mut self,
        segment: usize,
        packet: P,
        bytes: usize,
        indexed_local: Option<u64>,
    ) {
        self.entries.push_back(RingItem::Packet {
            segment,
            packet,
            bytes,
            indexed_local,
        });
        self.retained_bytes = self.retained_bytes.saturating_add(bytes);
        self.peak_bytes = self.peak_bytes.max(self.retained_bytes);
    }

    pub(crate) fn push_segment_end(&mut self, segment: usize) {
        self.entries.push_back(RingItem::SegmentEnd { segment });
    }

    /// Borrow the item `lookahead` entries ahead of `role`'s cursor without advancing it.
    pub(crate) fn peek_at(&self, role: CursorRole, lookahead: usize) -> Option<&RingItem<P>> {
        let seq = self.seq(role);
        let offset = usize::try_from(seq.checked_sub(self.base_seq).expect("cursor >= base_seq"))
            .expect("ring offset fits usize");
        self.entries.get(offset.checked_add(lookahead)?)
    }

    /// Borrow the next unread item for `role` without advancing the cursor.
    pub(crate) fn peek(&self, role: CursorRole) -> Option<&RingItem<P>> {
        self.peek_at(role, 0)
    }

    /// Advance `role` past its next unread item without cloning the packet payload.
    pub(crate) fn skip_next(&mut self, role: CursorRole) -> bool {
        if self.peek(role).is_none() {
            return false;
        }
        match role {
            CursorRole::Analysis => self.analysis_seq += 1,
            CursorRole::Render => self.render_seq += 1,
        }
        self.evict_consumed();
        true
    }

    /// Read the next item for `role` (`None` if demuxer must push more).
    pub(crate) fn next<E>(
        &mut self,
        role: CursorRole,
        clone_fn: impl Fn(&P) -> Result<P, E>,
    ) -> Result<Option<RingItem<P>>, E> {
        let seq = self.seq(role);
        let offset = usize::try_from(seq.checked_sub(self.base_seq).expect("cursor >= base_seq"))
            .expect("ring offset fits usize");
        if offset >= self.entries.len() {
            return Ok(None);
        }

        let other_seq = match role {
            CursorRole::Analysis => self.render_seq,
            CursorRole::Render => self.analysis_seq,
        };
        // If this cursor sits at the front of the ring and the other cursor is strictly ahead,
        // move the item out directly without cloning and advance `base_seq`.
        let item = if offset == 0 && other_seq > seq {
            let popped = self.entries.pop_front().expect("offset 0 exists");
            self.base_seq += 1;
            self.retained_bytes = self.retained_bytes.saturating_sub(popped.bytes());
            popped
        } else {
            match &self.entries[offset] {
                RingItem::Packet {
                    segment,
                    packet,
                    bytes,
                    indexed_local,
                } => RingItem::Packet {
                    segment: *segment,
                    packet: clone_fn(packet)?,
                    bytes: *bytes,
                    indexed_local: *indexed_local,
                },
                RingItem::SegmentEnd { segment } => RingItem::SegmentEnd { segment: *segment },
            }
        };

        match role {
            CursorRole::Analysis => self.analysis_seq += 1,
            CursorRole::Render => self.render_seq += 1,
        }
        self.evict_consumed();
        Ok(Some(item))
    }

    fn evict_consumed(&mut self) {
        let min_cursor = self.analysis_seq.min(self.render_seq);
        while self.base_seq < min_cursor {
            let popped = self
                .entries
                .pop_front()
                .expect("entry exists below min cursor");
            self.base_seq += 1;
            self.retained_bytes = self.retained_bytes.saturating_sub(popped.bytes());
        }
    }
}

/// Pure sparse-skip target planner for an indexed zero-delay segment inside the packet ring.
///
/// Given a non-due frame `cur_raw` (`cur_raw < next_due_raw`) inside a segment starting at
/// `seg_start_raw`, returns `Some(skip_until_raw)` when the analysis cursor can drop packets
/// strictly before `skip_until_raw` without decoding:
/// - If `next_due_raw >= seg_end_raw`, returns `Some(seg_end_raw)` (skip the rest of this segment).
/// - Otherwise finds the latest indexed keyframe `kf_raw <= next_due_raw` and returns
///   `Some(kf_raw)` if `kf_raw > cur_raw`.
pub(crate) fn plan_ring_sparse_skip(
    indexed_frame_count: Option<u64>,
    indexed_keyframes: &[(u64, i64)],
    seg_start_raw: u64,
    cur_raw: u64,
    next_due_raw: u64,
) -> Option<u64> {
    if cur_raw >= next_due_raw || cur_raw < seg_start_raw {
        return None;
    }
    let total = indexed_frame_count?;
    let seg_end_raw = seg_start_raw.saturating_add(total);
    if next_due_raw >= seg_end_raw {
        return (cur_raw < seg_end_raw).then_some(seg_end_raw);
    }
    let local_due = next_due_raw - seg_start_raw;
    let pos = indexed_keyframes.partition_point(|&(kf_local, _)| kf_local <= local_due);
    let &(kf_local, _) = pos.checked_sub(1).map(|i| &indexed_keyframes[i])?;
    let kf_raw = seg_start_raw.saturating_add(kf_local);
    (kf_raw > cur_raw).then_some(kf_raw)
}
