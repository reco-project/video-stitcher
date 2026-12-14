//! Non-blocking GPU hardware pass timestamp ring for `profiling` builds.
//!
//! Uses `wgpu::Features::TIMESTAMP_QUERY` pass-level timestamp writes resolved into
//! per-slot 256-byte-aligned slots and copied to 16-byte `MAP_READ` buffers.
//! Each resolved slot attaches `CommandEncoder::map_buffer_on_submit` so mapping
//! starts atomically with `queue.submit` and completes during the caller's existing
//! `device.poll` without extra synchronization stalls.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, TryRecvError};

use super::GpuContext;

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
    /// Acquired for encoding before `resolve_slot` attaches `map_buffer_on_submit`.
    Encoded,
    /// `resolve_slot` scheduled `map_buffer_on_submit`; awaiting completion non-blockingly.
    Mapping(Receiver<Result<(), wgpu::BufferAsyncError>>),
    /// Failed or lost slot; buffer is never reused.
    Retired,
}

/// Fixed-depth ring of GPU timestamp query pairs for one pass type.
pub(crate) struct GpuPassTimer<const N: usize> {
    gpu: GpuContext,
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    staging: [wgpu::Buffer; N],
    slots: [SlotState; N],
    in_flight: VecDeque<usize>,
    pending_encoded: Option<usize>,
    next_slot: usize,
    timestamp_period_ns: f32,
    pass_kind: GpuPassKind,
    disabled: bool,
    #[cfg(test)]
    collected_count: usize,
}

impl<const N: usize> GpuPassTimer<N> {
    /// Create a timestamp ring when the device supports `TIMESTAMP_QUERY` and reports
    /// a valid positive timestamp period. Returns `None` otherwise.
    pub(crate) fn new(
        gpu: &GpuContext,
        pass_kind: GpuPassKind,
        label_prefix: &str,
    ) -> Option<Self> {
        const {
            assert!(N >= 1, "GpuPassTimer requires at least 1 slot");
        }
        if gpu.is_device_lost() {
            return None;
        }
        let device = gpu.device();
        let queue = gpu.queue();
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
            gpu: gpu.clone(),
            query_set,
            resolve_buffer,
            staging,
            slots: std::array::from_fn(|_| SlotState::Idle),
            in_flight: VecDeque::with_capacity(N),
            pending_encoded: None,
            next_slot: 0,
            timestamp_period_ns,
            pass_kind,
            disabled: false,
            #[cfg(test)]
            collected_count: 0,
        })
    }

    /// Whether any submitted timestamp slots are still awaiting collection.
    pub(crate) fn has_in_flight(&self) -> bool {
        !self.in_flight.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn collected_count(&self) -> usize {
        self.collected_count
    }

    /// Reclaim any completed slots non-blockingly and acquire an idle slot for encoding.
    ///
    /// Returns `None` without stalling if the timer was disabled after a mapping failure
    /// or if all slots are still awaiting GPU completion.
    pub(crate) fn try_begin_slot(&mut self) -> Option<usize> {
        if self.disabled || self.gpu.is_device_lost() {
            self.disabled = true;
            self.in_flight.clear();
            return None;
        }
        // Recover cleanly if a previous pass returned early before `resolve_slot`.
        if let Some(abandoned) = self.pending_encoded.take() {
            self.slots[abandoned] = SlotState::Idle;
        }
        let _ = self.collect_ready();
        if self.disabled {
            return None;
        }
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

    /// Encode query resolution, staging copy, and submit-bound async readback for `slot`.
    ///
    /// Using `map_buffer_on_submit` ties the `map_async` request directly to this command
    /// buffer's `queue.submit`, so synchronous readbacks and final frames complete their
    /// timestamp mappings on the caller's existing wait without extra polls. If the command
    /// buffer is dropped unsubmitted, the channel disconnects without mapping the buffer.
    pub(crate) fn resolve_slot(&mut self, encoder: &mut wgpu::CommandEncoder, slot: usize) {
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
        let (tx, rx) = mpsc::sync_channel(1);
        encoder.map_buffer_on_submit(&self.staging[slot], wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        if self.pending_encoded == Some(slot) {
            self.pending_encoded = None;
        }
        self.slots[slot] = SlotState::Mapping(rx);
        self.in_flight.push_back(slot);
    }

    /// Non-blockingly collect all ready timestamp pairs in FIFO order and emit tracing events.
    ///
    /// Returns the collected durations in milliseconds.
    pub(crate) fn collect_ready(&mut self) -> Vec<f64> {
        if self.gpu.is_device_lost() {
            // Device destruction snatches backing buffers during the same `poll()`
            // that fires completed map callbacks; never call `get_mapped_range()` or
            // `unmap()` on a lost/destroyed device.
            self.disabled = true;
            self.in_flight.clear();
            for slot in &mut self.slots {
                *slot = SlotState::Retired;
            }
            return Vec::new();
        }
        let mut collected = Vec::new();
        while let Some(&slot) = self.in_flight.front() {
            let status = match &self.slots[slot] {
                SlotState::Mapping(rx) => rx.try_recv(),
                SlotState::Idle | SlotState::Encoded | SlotState::Retired => {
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
                    self.slots[slot] = if self.disabled {
                        SlotState::Retired
                    } else {
                        SlotState::Idle
                    };
                    if let Some(ms) = duration_ms {
                        emit_gpu_timing(self.pass_kind, ms);
                        #[cfg(test)]
                        {
                            self.collected_count += 1;
                        }
                        collected.push(ms);
                    }
                }
                Ok(Err(_)) => {
                    // wgpu already transitioned failed/cancelled/destroyed mappings back to
                    // Idle (or destroyed); calling `unmap()` here would raise `NotMapped`.
                    // Retire the slot and disable further timing so lost devices stay silent.
                    self.in_flight.pop_front();
                    self.slots[slot] = SlotState::Retired;
                    self.disabled = true;
                }
                Err(TryRecvError::Disconnected) => {
                    // Command buffer was dropped before `queue.submit` (or teardown dropped
                    // the callback); `map_async` never mapped the buffer, so do not `unmap()`.
                    self.in_flight.pop_front();
                    self.slots[slot] = if self.disabled {
                        SlotState::Retired
                    } else {
                        SlotState::Idle
                    };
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
    use std::sync::{Arc, Mutex};

    use super::*;

    fn capture_uncaptured_errors(device: &wgpu::Device) -> Arc<Mutex<Vec<String>>> {
        let errors = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&errors);
        device.on_uncaptured_error(Arc::new(move |err| {
            sink.lock().unwrap().push(err.to_string());
        }));
        errors
    }

    #[test]
    fn gpu_pass_timer_records_compute_duration_and_reuses_single_slot() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = capture_uncaptured_errors(gpu.device());
        if !gpu
            .device()
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            assert!(GpuPassTimer::<1>::new(&gpu, GpuPassKind::YuvConvert, "test").is_none());
            return;
        }
        let mut timer = GpuPassTimer::<1>::new(&gpu, GpuPassKind::YuvConvert, "test")
            .expect("timestamp timer created when TIMESTAMP_QUERY is enabled");

        let slot = timer.try_begin_slot().expect("slot 0 available");
        assert_eq!(slot, 0);
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        {
            let _pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ts_test_compute"),
                timestamp_writes: Some(timer.compute_timestamp_writes(slot)),
            });
        }
        timer.resolve_slot(&mut enc, slot);
        // Single-slot ring is busy while in flight.
        assert!(timer.try_begin_slot().is_none());
        let sub = gpu.queue().submit(Some(enc.finish()));
        gpu.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: None,
            })
            .unwrap();
        let samples = timer.collect_ready();
        assert_eq!(samples.len(), 1);
        assert!(samples[0].is_finite() && samples[0] >= 0.0);
        // Slot 0 is genuinely recycled to Idle after collection.
        assert_eq!(timer.try_begin_slot(), Some(0));
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }

    #[test]
    fn gpu_pass_timer_recovers_unsubmitted_command_buffer_without_unmap() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = capture_uncaptured_errors(gpu.device());
        let Some(mut timer) = GpuPassTimer::<1>::new(&gpu, GpuPassKind::YuvConvert, "unsubmitted")
        else {
            return;
        };

        let slot = timer.try_begin_slot().expect("slot 0 available");
        {
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            {
                let _pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ts_unsubmitted"),
                    timestamp_writes: Some(timer.compute_timestamp_writes(slot)),
                });
            }
            timer.resolve_slot(&mut enc, slot);
            // Drop `enc` without calling `queue.submit`.
        }
        assert!(timer.collect_ready().is_empty());
        assert_eq!(timer.try_begin_slot(), Some(0));
        let _ = gpu.device().poll(wgpu::PollType::Poll);
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }

    #[test]
    fn gpu_pass_timer_cancelled_map_does_not_trigger_second_unmap_error() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = capture_uncaptured_errors(gpu.device());
        let Some(mut timer) = GpuPassTimer::<1>::new(&gpu, GpuPassKind::YuvConvert, "cancelled")
        else {
            return;
        };

        let slot = timer.try_begin_slot().expect("slot 0 available");
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        {
            let _pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ts_cancelled"),
                timestamp_writes: Some(timer.compute_timestamp_writes(slot)),
            });
        }
        timer.resolve_slot(&mut enc, slot);
        let sub = gpu.queue().submit(Some(enc.finish()));
        // Cancel the pending `map_async` before polling so wgpu transitions the buffer to
        // Idle and delivers `Err(BufferAsyncError)`.
        timer.staging[slot].unmap();
        assert!(timer.collect_ready().is_empty());
        assert!(timer.try_begin_slot().is_none());
        let _ = gpu.device().poll(wgpu::PollType::Wait {
            submission_index: Some(sub),
            timeout: None,
        });
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }

    #[test]
    fn gpu_pass_timer_handles_device_destroy_without_validation_error() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = capture_uncaptured_errors(gpu.device());
        let Some(mut timer) = GpuPassTimer::<2>::new(&gpu, GpuPassKind::Stitch, "destroyed") else {
            return;
        };

        let slot = timer.try_begin_slot().expect("slot 0 available");
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        {
            let _pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ts_destroyed"),
                timestamp_writes: Some(timer.compute_timestamp_writes(slot)),
            });
        }
        timer.resolve_slot(&mut enc, slot);
        let sub = gpu.queue().submit(Some(enc.finish()));
        gpu.device().destroy();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        if let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) {
            let _ = gpu.device().poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: Some(remaining),
            });
        }
        while !gpu.is_device_lost() && std::time::Instant::now() < deadline {
            let _ = gpu.device().poll(wgpu::PollType::Poll);
            if !gpu.is_device_lost() {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        assert!(gpu.is_device_lost());
        assert!(timer.collect_ready().is_empty());
        assert!(timer.try_begin_slot().is_none());
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }
}
