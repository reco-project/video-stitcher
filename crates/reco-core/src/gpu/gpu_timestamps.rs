//! Non-blocking GPU hardware pass timestamp ring for `profiling` builds.
//!
//! Uses `wgpu::Features::TIMESTAMP_QUERY` pass-level timestamp writes resolved into
//! per-slot 256-byte-aligned slots and copied to 16-byte `MAP_READ` buffers.
//! Timestamps are collected strictly non-blockingly (`try_recv`) piggybacking on
//! existing `device.poll` calls (such as [`super::staging_ring::StagingRing`]), so
//! hardware GPU pass timing never introduces extra GPU synchronization stalls.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, TryRecvError};

const TIMESTAMP_PAIR_BYTES: u64 = 16;

/// GPU pass identity for structured tracing output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuPassKind {
    /// Main panoramic stitch render pass (`stitch_pass`).
    Stitch,
    /// Render-target RGBA/RGB10A2 to NV12/P010 compute conversion pass (`yuv_compute`).
    YuvConvert,
}

enum SlotState {
    /// Unmapped and available for GPU writes.
    Idle,
    /// Encoded into a command buffer not yet submitted to the queue.
    Encoded,
    /// Submitted and `map_async(Read)` requested; awaiting completion without blocking.
    Mapping(Receiver<Result<(), wgpu::BufferAsyncError>>),
}

/// Fixed-depth ring of GPU timestamp query pairs for one pass type.
pub(crate) struct GpuPassTimer<const N: usize> {
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    staging: [wgpu::Buffer; N],
    slots: [SlotState; N],
    in_flight: VecDeque<usize>,
    pending_encoded: Option<usize>,
    next_slot: usize,
    timestamp_period_ns: f32,
    pass_kind: GpuPassKind,
}

impl<const N: usize> GpuPassTimer<N> {
    /// Create a timestamp ring when the device supports `TIMESTAMP_QUERY` and reports
    /// a valid positive timestamp period. Returns `None` otherwise.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass_kind: GpuPassKind,
        label_prefix: &str,
    ) -> Option<Self> {
        const {
            assert!(N >= 1, "GpuPassTimer requires at least 1 slot");
        }
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let timestamp_period_ns = queue.get_timestamp_period();
        if !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 {
            return None;
        }
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some(&format!("{label_prefix}_timestamps")),
            ty: wgpu::QueryType::Timestamp,
            count: (N * 2) as u32,
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label_prefix}_ts_resolve")),
            size: (N as u64) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label_prefix}_ts_staging_{i}")),
                size: TIMESTAMP_PAIR_BYTES,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        Some(Self {
            query_set,
            resolve_buffer,
            staging,
            slots: std::array::from_fn(|_| SlotState::Idle),
            in_flight: VecDeque::with_capacity(N),
            pending_encoded: None,
            next_slot: 0,
            timestamp_period_ns,
            pass_kind,
        })
    }

    /// Reclaim any completed slots non-blockingly and acquire an idle slot for encoding.
    ///
    /// Returns `None` without stalling if all slots are still awaiting GPU completion.
    pub(crate) fn try_begin_slot(&mut self) -> Option<usize> {
        // Recover cleanly if a previous command buffer was encoded and dropped without submit.
        if let Some(abandoned) = self.pending_encoded.take() {
            self.slots[abandoned] = SlotState::Idle;
        }
        let _ = self.collect_ready();
        for offset in 0..N {
            let slot = (self.next_slot + offset) % N;
            if matches!(self.slots[slot], SlotState::Idle) {
                self.slots[slot] = SlotState::Encoded;
                self.pending_encoded = Some(slot);
                self.next_slot = (slot + 1) % N;
                return Some(slot);
            }
        }
        None
    }

    /// Timestamp write attachment for a render pass using `slot`.
    pub(crate) fn render_timestamp_writes(
        &self,
        slot: usize,
    ) -> wgpu::RenderPassTimestampWrites<'_> {
        let base = (slot * 2) as u32;
        wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        }
    }

    /// Timestamp write attachment for a compute pass using `slot`.
    pub(crate) fn compute_timestamp_writes(
        &self,
        slot: usize,
    ) -> wgpu::ComputePassTimestampWrites<'_> {
        let base = (slot * 2) as u32;
        wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        }
    }

    /// Encode query resolution and staging copy for `slot` into `encoder`.
    pub(crate) fn resolve_slot(&self, encoder: &mut wgpu::CommandEncoder, slot: usize) {
        let base = (slot * 2) as u32;
        let resolve_offset = (slot as u64) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
        encoder.resolve_query_set(
            &self.query_set,
            base..base + 2,
            &self.resolve_buffer,
            resolve_offset,
        );
        encoder.copy_buffer_to_buffer(
            &self.resolve_buffer,
            resolve_offset,
            &self.staging[slot],
            0,
            TIMESTAMP_PAIR_BYTES,
        );
    }

    /// Schedule asynchronous readback for the most recently encoded slot after `queue.submit`,
    /// and harvest any previously submitted slots that have already completed.
    pub(crate) fn mark_submitted(&mut self) {
        if let Some(slot) = self.pending_encoded.take() {
            let (tx, rx) = mpsc::sync_channel(1);
            self.staging[slot]
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
            self.slots[slot] = SlotState::Mapping(rx);
            self.in_flight.push_back(slot);
        }
        let _ = self.collect_ready();
    }

    /// Non-blockingly collect all ready timestamp pairs in FIFO order and emit tracing events.
    ///
    /// Returns the collected durations in milliseconds.
    pub(crate) fn collect_ready(&mut self) -> Vec<f64> {
        let mut collected = Vec::new();
        while let Some(&slot) = self.in_flight.front() {
            let status = match &self.slots[slot] {
                SlotState::Mapping(rx) => rx.try_recv(),
                SlotState::Idle | SlotState::Encoded => {
                    self.in_flight.pop_front();
                    continue;
                }
            };
            match status {
                Ok(Ok(())) => {
                    self.in_flight.pop_front();
                    let duration_ms = {
                        let mapped = self.staging[slot].slice(..).get_mapped_range();
                        let ticks: &[u64] = bytemuck::cast_slice(&mapped);
                        let (start, end) = (ticks[0], ticks[1]);
                        (end >= start)
                            .then(|| {
                                (end - start) as f64 * f64::from(self.timestamp_period_ns)
                                    / 1_000_000.0
                            })
                            .filter(|ms| ms.is_finite())
                    };
                    self.staging[slot].unmap();
                    self.slots[slot] = SlotState::Idle;
                    if let Some(ms) = duration_ms {
                        emit_gpu_timing(self.pass_kind, ms);
                        collected.push(ms);
                    }
                }
                Ok(Err(_)) | Err(TryRecvError::Disconnected) => {
                    self.in_flight.pop_front();
                    self.staging[slot].unmap();
                    self.slots[slot] = SlotState::Idle;
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        collected
    }
}

fn emit_gpu_timing(pass_kind: GpuPassKind, duration_ms: f64) {
    match pass_kind {
        GpuPassKind::Stitch => {
            tracing::debug!(
                target: "reco::gpu_timing",
                gpu_stitch_ms = duration_ms,
                "gpu_stitch_pass"
            );
        }
        GpuPassKind::YuvConvert => {
            tracing::debug!(
                target: "reco::gpu_timing",
                gpu_yuv_convert_ms = duration_ms,
                "gpu_yuv_convert_pass"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_pass_timer_records_compute_duration_when_supported() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        if !gpu
            .device()
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            assert!(
                GpuPassTimer::<2>::new(gpu.device(), gpu.queue(), GpuPassKind::YuvConvert, "test")
                    .is_none()
            );
            return;
        }
        let mut timer =
            GpuPassTimer::<2>::new(gpu.device(), gpu.queue(), GpuPassKind::YuvConvert, "test")
                .expect("timestamp timer created when TIMESTAMP_QUERY is enabled");

        let slot = timer.try_begin_slot().expect("slot 0 available");
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        {
            let _pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ts_test_compute"),
                timestamp_writes: Some(timer.compute_timestamp_writes(slot)),
            });
        }
        timer.resolve_slot(&mut enc, slot);
        let sub = gpu.queue().submit(Some(enc.finish()));
        timer.mark_submitted();
        gpu.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: None,
            })
            .unwrap();
        let samples = timer.collect_ready();
        assert_eq!(samples.len(), 1);
        assert!(samples[0].is_finite() && samples[0] >= 0.0);
        // Slot is recycled to Idle after collection.
        assert!(timer.try_begin_slot().is_some());
    }
}
