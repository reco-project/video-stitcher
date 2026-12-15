//! Non-blocking GPU hardware pass timestamp ring for `profiling` builds.
//!
//! Uses `wgpu::Features::TIMESTAMP_QUERY` pass-level timestamp writes resolved into
//! per-slot 256-byte-aligned slots and copied to 16-byte `MAP_READ` buffers.
//!
//! On Vulkan/DX12, each pass resolves its query pair and attaches
//! `CommandEncoder::map_buffer_on_submit` in the same command buffer so mapping
//! completes on the caller's existing `device.poll` without extra submissions.
//!
//! On Metal (Apple Silicon TBDR), resolving `MTLCounterSampleBuffer` in the same
//! command buffer as the render/compute pass can read unwritten `(positive, 0)` /
//! `(0, 0)` values or stale ticks from an earlier use of the slot. Metal therefore
//! uses a two-phase deferred pipeline:
//! 1. The pass submission attaches `CommandEncoder::on_submitted_work_done` to mark
//!    the slot `ReadyToResolve` once the GPU has retired the pass.
//! 2. Ready slots are resolved on the *next* command encoder (zero extra submits and
//!    zero blocking waits on the streaming hot path) or via a tiny explicit resolve
//!    submission on synchronous readback / end-of-stream flush (`flush_ready`).

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, TryRecvError};

use super::GpuContext;
use crate::telemetry::GpuPassTimestampCoverage;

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
    /// Acquired for encoding before `resolve_slot` / `finish_pass` attaches tracking.
    Encoded,
    /// Deferred mode (Metal): pass command buffer submitted; awaiting GPU completion
    /// before encoding `resolve_query_set` on a subsequent submission.
    AwaitingPass(Receiver<()>),
    /// Deferred mode (Metal): originating pass has completed on the GPU and its query
    /// pair is ready to be resolved in the next command encoder or explicit flush.
    ReadyToResolve,
    /// `resolve_query_set` + staging copy + `map_buffer_on_submit` scheduled; awaiting
    /// readback non-blockingly.
    Mapping {
        rx: Receiver<Result<(), wgpu::BufferAsyncError>>,
        /// True when resolving a previously completed deferred pass (`ReadyToResolve`);
        /// if the piggybacked command encoder is dropped unsubmitted, the slot returns
        /// to `ReadyToResolve` instead of discarding its captured ticks.
        from_deferred: bool,
    },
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
    /// Last accepted nonzero `(start, end)` tick pair observed for each slot, used to
    /// guard against stale repeated hardware counter samples on slot reuse.
    last_ticks: [Option<(u64, u64)>; N],
    awaiting_pass: VecDeque<usize>,
    ready_to_resolve: VecDeque<usize>,
    in_flight: VecDeque<usize>,
    pending_encoded: Option<usize>,
    next_slot: usize,
    timestamp_period_ns: f32,
    pass_kind: GpuPassKind,
    deferred_resolve: bool,
    disabled: bool,
    attempted: u64,
    collected: u64,
    skipped: u64,
    #[cfg(test)]
    collected_samples: Vec<f64>,
    #[cfg(test)]
    collected_ticks: Vec<(u64, u64)>,
}

impl<const N: usize> GpuPassTimer<N> {
    /// Create a timestamp ring when the device supports `TIMESTAMP_QUERY` and reports
    /// a valid positive timestamp period. Returns `None` otherwise.
    pub(crate) fn new(
        gpu: &GpuContext,
        pass_kind: GpuPassKind,
        label_prefix: &str,
    ) -> Option<Self> {
        Self::new_inner(gpu, pass_kind, label_prefix, gpu.is_metal())
    }

    #[cfg(test)]
    pub(crate) fn new_with_deferred_resolve(
        gpu: &GpuContext,
        pass_kind: GpuPassKind,
        label_prefix: &str,
        deferred_resolve: bool,
    ) -> Option<Self> {
        Self::new_inner(gpu, pass_kind, label_prefix, deferred_resolve)
    }

    fn new_inner(
        gpu: &GpuContext,
        pass_kind: GpuPassKind,
        label_prefix: &str,
        deferred_resolve: bool,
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
            usage: wgpu::BufferUsages::QUERY_RESOLVE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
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
            last_ticks: [None; N],
            awaiting_pass: VecDeque::with_capacity(N),
            ready_to_resolve: VecDeque::with_capacity(N),
            in_flight: VecDeque::with_capacity(N),
            pending_encoded: None,
            next_slot: 0,
            timestamp_period_ns,
            pass_kind,
            deferred_resolve,
            disabled: false,
            attempted: 0,
            collected: 0,
            skipped: 0,
            #[cfg(test)]
            collected_samples: Vec::new(),
            #[cfg(test)]
            collected_ticks: Vec::new(),
        })
    }

    /// Whether any submitted timestamp slots are still awaiting completion, resolution,
    /// or readback.
    #[cfg(test)]
    pub(crate) fn has_in_flight(&self) -> bool {
        !self.in_flight.is_empty()
            || !self.awaiting_pass.is_empty()
            || !self.ready_to_resolve.is_empty()
    }

    /// Coverage counters (`attempted`, `collected`, `skipped`) for this pass timer.
    pub(crate) fn coverage(&self) -> GpuPassTimestampCoverage {
        GpuPassTimestampCoverage {
            attempted: self.attempted,
            collected: self.collected,
            skipped: self.skipped,
        }
    }

    #[cfg(test)]
    pub(crate) fn collected_count(&self) -> usize {
        self.collected as usize
    }

    #[cfg(test)]
    pub(crate) fn collected_samples(&self) -> &[f64] {
        &self.collected_samples
    }

    #[cfg(test)]
    pub(crate) fn collected_ticks(&self) -> &[(u64, u64)] {
        &self.collected_ticks
    }

    fn retire_all(&mut self) {
        self.disabled = true;
        let dropped = u64::from(self.pending_encoded.is_some())
            + self.awaiting_pass.len() as u64
            + self.ready_to_resolve.len() as u64
            + self.in_flight.len() as u64;
        self.skipped += dropped;
        self.pending_encoded = None;
        self.awaiting_pass.clear();
        self.ready_to_resolve.clear();
        self.in_flight.clear();
        for slot in &mut self.slots {
            *slot = SlotState::Retired;
        }
    }

    /// Reclaim any completed slots non-blockingly and acquire an idle slot for encoding.
    ///
    /// Returns `None` without stalling if the timer was disabled after a mapping failure
    /// or if all slots are still awaiting GPU completion or resolution.
    pub(crate) fn try_begin_slot(&mut self) -> Option<usize> {
        self.attempted += 1;
        if self.disabled || self.gpu.is_device_lost() {
            self.retire_all();
            self.skipped += 1;
            return None;
        }
        // Recover cleanly if a previous pass returned early before `resolve_slot`.
        if let Some(abandoned) = self.pending_encoded.take() {
            self.slots[abandoned] = SlotState::Idle;
            self.skipped += 1;
        }
        let _ = self.collect_ready();
        if self.disabled {
            self.skipped += 1;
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
        self.skipped += 1;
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

    /// Finish timestamp bookkeeping for a command encoder: piggyback any deferred
    /// resolutions from earlier completed passes (even if `slot` is `None` so a full
    /// ring always drains), then track `slot` if one was acquired.
    pub(crate) fn finish_pass(&mut self, encoder: &mut wgpu::CommandEncoder, slot: Option<usize>) {
        if self.disabled || self.gpu.is_device_lost() {
            self.retire_all();
            return;
        }
        if self.deferred_resolve {
            self.encode_pending_resolves(encoder);
        }
        if let Some(slot) = slot {
            self.resolve_slot(encoder, slot);
        }
    }

    /// Encode query resolution / completion tracking for `slot`.
    ///
    /// On Vulkan/DX12, encodes `resolve_query_set` + staging copy + `map_buffer_on_submit`
    /// directly in `encoder`. On Metal (`deferred_resolve == true`), piggybacks any earlier
    /// completed slots' resolutions onto `encoder` and attaches `on_submitted_work_done`
    /// for `slot` so `slot` is resolved only on a subsequent submission after its pass has
    /// retired on the GPU.
    pub(crate) fn resolve_slot(&mut self, encoder: &mut wgpu::CommandEncoder, slot: usize) {
        if self.pending_encoded == Some(slot) {
            self.pending_encoded = None;
        }
        if self.disabled || self.gpu.is_device_lost() {
            self.retire_all();
            return;
        }
        if self.deferred_resolve {
            self.encode_pending_resolves(encoder);
            let (tx, rx) = mpsc::sync_channel(1);
            encoder.on_submitted_work_done(move || {
                let _ = tx.send(());
            });
            self.slots[slot] = SlotState::AwaitingPass(rx);
            self.awaiting_pass.push_back(slot);
        } else {
            self.encode_resolve_and_map(encoder, slot, false);
        }
    }

    fn encode_pending_resolves(&mut self, encoder: &mut wgpu::CommandEncoder) {
        while let Some(slot) = self.ready_to_resolve.pop_front() {
            if !matches!(self.slots[slot], SlotState::ReadyToResolve) {
                continue;
            }
            self.encode_resolve_and_map(encoder, slot, true);
        }
    }

    fn encode_resolve_and_map(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        slot: usize,
        from_deferred: bool,
    ) {
        let base = (slot * 2) as u32;
        let resolve_offset = (slot as u64) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
        // Clear the 16-byte resolve slice first so an unwritten query never leaks stale
        // bytes from a prior resolution through the shared resolve buffer.
        encoder.clear_buffer(
            &self.resolve_buffer,
            resolve_offset,
            Some(TIMESTAMP_PAIR_BYTES),
        );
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
        self.slots[slot] = SlotState::Mapping { rx, from_deferred };
        self.in_flight.push_back(slot);
    }

    fn accept_ticks(&mut self, slot: usize, start: u64, end: u64) -> Option<f64> {
        // Reject unwritten zero endpoints, Metal's `MTLCounterErrorValue` (`u64::MAX`),
        // and inverted pairs before mutating `last_ticks` so invalid hardware samples
        // cannot overwrite history and allow a subsequent stale repeat through.
        if start == 0 || end == 0 || start == u64::MAX || end == u64::MAX || end < start {
            return None;
        }
        let duration_ms = (end - start) as f64 * f64::from(self.timestamp_period_ns) / 1_000_000.0;
        if !duration_ms.is_finite() {
            return None;
        }
        // Reject exact repeats of an earlier hardware `(start, end)` pair on the same slot.
        if self.last_ticks[slot] == Some((start, end)) {
            return None;
        }
        self.last_ticks[slot] = Some((start, end));
        Some(duration_ms)
    }

    /// Non-blockingly collect all ready timestamp pairs in FIFO order and emit tracing
    /// events, and promote any completed deferred passes to `ReadyToResolve`.
    ///
    /// Returns the collected durations in milliseconds.
    pub(crate) fn collect_ready(&mut self) -> Vec<f64> {
        if self.gpu.is_device_lost() {
            // Device destruction snatches backing buffers during the same `poll()`
            // that fires completed map callbacks; never call `get_mapped_range()` or
            // `unmap()` on a lost/destroyed device.
            self.retire_all();
            return Vec::new();
        }
        let mut collected = Vec::new();
        while let Some(&slot) = self.in_flight.front() {
            let (status, from_deferred) = match &self.slots[slot] {
                SlotState::Mapping { rx, from_deferred } => (rx.try_recv(), *from_deferred),
                SlotState::Idle
                | SlotState::Encoded
                | SlotState::AwaitingPass(_)
                | SlotState::ReadyToResolve
                | SlotState::Retired => {
                    self.in_flight.pop_front();
                    continue;
                }
            };
            match status {
                Ok(Ok(())) => {
                    self.in_flight.pop_front();
                    let (start, end) = {
                        let mapped = self.staging[slot].slice(..).get_mapped_range();
                        let ticks: &[u64] = bytemuck::cast_slice(&mapped);
                        (ticks[0], ticks[1])
                    };
                    self.staging[slot].unmap();
                    self.slots[slot] = if self.disabled {
                        SlotState::Retired
                    } else {
                        SlotState::Idle
                    };
                    if let Some(ms) = self.accept_ticks(slot, start, end) {
                        emit_gpu_timing(self.pass_kind, ms);
                        self.collected += 1;
                        #[cfg(test)]
                        {
                            self.collected_samples.push(ms);
                            self.collected_ticks.push((start, end));
                        }
                        collected.push(ms);
                    } else {
                        self.skipped += 1;
                    }
                }
                Ok(Err(_)) => {
                    // wgpu already transitioned failed/cancelled/destroyed mappings back to
                    // Idle (or destroyed); calling `unmap()` here would raise `NotMapped`.
                    // Retire the slot and disable further timing so lost devices stay silent.
                    self.in_flight.pop_front();
                    self.slots[slot] = SlotState::Retired;
                    self.disabled = true;
                    self.skipped += 1;
                }
                Err(TryRecvError::Disconnected) => {
                    // Command buffer was dropped before `queue.submit` (or teardown dropped
                    // the callback); `map_async` never mapped the buffer, so do not `unmap()`.
                    // Preserve already-completed deferred passes so a later encoder or flush
                    // can still resolve their hardware timestamps.
                    self.in_flight.pop_front();
                    if self.disabled {
                        self.slots[slot] = SlotState::Retired;
                        self.skipped += 1;
                    } else if from_deferred {
                        self.slots[slot] = SlotState::ReadyToResolve;
                        self.ready_to_resolve.push_back(slot);
                    } else {
                        self.slots[slot] = SlotState::Idle;
                        self.skipped += 1;
                    }
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        while let Some(&slot) = self.awaiting_pass.front() {
            let status = match &self.slots[slot] {
                SlotState::AwaitingPass(rx) => rx.try_recv(),
                SlotState::Idle
                | SlotState::Encoded
                | SlotState::ReadyToResolve
                | SlotState::Mapping { .. }
                | SlotState::Retired => {
                    self.awaiting_pass.pop_front();
                    continue;
                }
            };
            match status {
                Ok(()) => {
                    self.awaiting_pass.pop_front();
                    if self.disabled {
                        self.slots[slot] = SlotState::Retired;
                    } else {
                        self.slots[slot] = SlotState::ReadyToResolve;
                        self.ready_to_resolve.push_back(slot);
                    }
                }
                Err(TryRecvError::Disconnected) => {
                    // Pass command buffer was dropped before `queue.submit`.
                    self.awaiting_pass.pop_front();
                    self.slots[slot] = if self.disabled {
                        SlotState::Retired
                    } else {
                        SlotState::Idle
                    };
                    self.skipped += 1;
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        collected
    }

    /// Wait for any submitted passes and pending mappings to complete, then in deferred
    /// mode (Metal) submit and wait on a tiny resolve-only command buffer so no final
    /// pass samples are lost. Intended only for synchronous readbacks, end-of-stream
    /// drains, and teardown, never for the streaming hot path.
    pub(crate) fn flush_ready(&mut self) -> Vec<f64> {
        let mut collected = self.collect_ready();
        if self.disabled || self.gpu.is_device_lost() {
            return collected;
        }
        if !self.in_flight.is_empty() || !self.awaiting_pass.is_empty() {
            let _ = self.gpu.device().poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            collected.extend(self.collect_ready());
        }
        if !self.deferred_resolve
            || self.ready_to_resolve.is_empty()
            || self.disabled
            || self.gpu.is_device_lost()
        {
            return collected;
        }
        let mut enc = self
            .gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ts_deferred_resolve"),
            });
        self.encode_pending_resolves(&mut enc);
        let sub = self.gpu.queue().submit(Some(enc.finish()));
        let _ = self.gpu.device().poll(wgpu::PollType::Wait {
            submission_index: Some(sub),
            timeout: None,
        });
        collected.extend(self.collect_ready());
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

    struct NonEmptyCompute {
        pipeline: wgpu::ComputePipeline,
        bind_group: wgpu::BindGroup,
    }

    impl NonEmptyCompute {
        fn new(device: &wgpu::Device) -> Self {
            const WGSL: &str = r#"
                @group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;
                @compute @workgroup_size(64)
                fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                    let i = gid.x;
                    if (i < arrayLength(&out_buf)) {
                        out_buf[i] = out_buf[i] + i + 1u;
                    }
                }
            "#;
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ts_test_compute_shader"),
                source: wgpu::ShaderSource::Wgsl(WGSL.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ts_test_compute_pipeline"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ts_test_compute_buf"),
                size: 4096,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ts_test_compute_bg"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            Self {
                pipeline,
                bind_group,
            }
        }

        fn dispatch(
            &self,
            enc: &mut wgpu::CommandEncoder,
            timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
        ) {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ts_test_compute"),
                timestamp_writes,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(16, 1, 1);
        }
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
        let work = NonEmptyCompute::new(gpu.device());
        let mut timer = GpuPassTimer::<1>::new(&gpu, GpuPassKind::YuvConvert, "test")
            .expect("timestamp timer created when TIMESTAMP_QUERY is enabled");

        let slot = timer.try_begin_slot().expect("slot 0 available");
        assert_eq!(slot, 0);
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        work.dispatch(&mut enc, Some(timer.compute_timestamp_writes(slot)));
        timer.finish_pass(&mut enc, Some(slot));
        // Single-slot ring is busy while in flight.
        assert!(timer.try_begin_slot().is_none());
        let sub = gpu.queue().submit(Some(enc.finish()));
        gpu.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub),
                timeout: None,
            })
            .unwrap();
        let samples = timer.flush_ready();
        assert_eq!(samples.len(), 1);
        assert!(samples[0].is_finite() && samples[0] >= 0.0);
        assert_ne!(timer.collected_ticks()[0], (0, 0));
        // Slot 0 is genuinely recycled to Idle after collection.
        assert_eq!(timer.try_begin_slot(), Some(0));
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }

    #[test]
    fn gpu_pass_timer_deferred_resolve_piggybacks_and_flushes_all_frames() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = capture_uncaptured_errors(gpu.device());
        let Some(mut timer) = GpuPassTimer::<8>::new_with_deferred_resolve(
            &gpu,
            GpuPassKind::YuvConvert,
            "deferred_stream",
            true,
        ) else {
            return;
        };
        let work = NonEmptyCompute::new(gpu.device());

        const FRAMES: usize = 12;
        let mut streamed_samples = 0usize;
        let mut last_sub = None;
        for _ in 0..FRAMES {
            let slot = timer.try_begin_slot();
            assert!(slot.is_some(), "8-slot deferred ring should not starve");
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            work.dispatch(&mut enc, slot.map(|s| timer.compute_timestamp_writes(s)));
            timer.finish_pass(&mut enc, slot);
            let sub = gpu.queue().submit(Some(enc.finish()));
            // Wait on the previous submission (mimicking StagingRing cadence) so completed
            // passes advance to ReadyToResolve and piggyback onto the next frame's encoder.
            if let Some(prev) = last_sub.replace(sub) {
                gpu.device()
                    .poll(wgpu::PollType::Wait {
                        submission_index: Some(prev),
                        timeout: None,
                    })
                    .unwrap();
                streamed_samples += timer.collect_ready().len();
            }
        }
        if let Some(sub) = last_sub {
            gpu.device()
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(sub),
                    timeout: None,
                })
                .unwrap();
        }
        assert!(
            streamed_samples > 0,
            "deferred piggybacking must collect samples during streaming without extra submits"
        );
        let flushed = timer.flush_ready();
        assert!(!flushed.is_empty());
        assert_eq!(timer.collected_count(), FRAMES);
        assert!(!timer.has_in_flight());
        for w in timer.collected_ticks().windows(2) {
            assert_ne!(w[0], (0, 0));
            assert_ne!(w[1], (0, 0));
            assert_ne!(
                w[0], w[1],
                "consecutive frames must not emit stale repeated ticks"
            );
        }
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }

    #[test]
    fn gpu_pass_timer_rejects_zero_and_stale_repeated_tick_pairs() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let Some(mut timer) = GpuPassTimer::<2>::new_with_deferred_resolve(
            &gpu,
            GpuPassKind::Stitch,
            "stale_guard",
            true,
        ) else {
            return;
        };
        assert!(timer.accept_ticks(0, 0, 0).is_none());
        assert!(timer.accept_ticks(0, 0, 1500).is_none());
        assert!(timer.accept_ticks(0, 1000, 0).is_none());
        assert!(timer.accept_ticks(0, 1000, u64::MAX).is_none());
        assert!(timer.accept_ticks(0, u64::MAX, u64::MAX).is_none());
        let first = timer
            .accept_ticks(0, 1000, 1500)
            .expect("fresh nonzero pair accepted");
        assert!(first > 0.0);
        // Invalid/inverted pairs must not overwrite `last_ticks` history.
        assert!(timer.accept_ticks(0, 2000, 1500).is_none());
        assert!(
            timer.accept_ticks(0, 1000, 1500).is_none(),
            "exact repeat of prior slot ticks must remain rejected after inverted pair"
        );
        let next = timer
            .accept_ticks(0, 2000, 2600)
            .expect("subsequent fresh pair on same slot accepted");
        assert!(next > 0.0);
    }

    #[test]
    fn gpu_pass_timer_unsubmitted_piggyback_preserves_ready_deferred_sample() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = capture_uncaptured_errors(gpu.device());
        let Some(mut timer) = GpuPassTimer::<4>::new_with_deferred_resolve(
            &gpu,
            GpuPassKind::YuvConvert,
            "deferred_unsubmitted_piggyback",
            true,
        ) else {
            return;
        };
        let work = NonEmptyCompute::new(gpu.device());

        // Submit pass 0 and wait for it to retire to `ReadyToResolve`.
        let slot0 = timer.try_begin_slot().expect("slot 0 available");
        let mut enc0 = gpu.device().create_command_encoder(&Default::default());
        work.dispatch(&mut enc0, Some(timer.compute_timestamp_writes(slot0)));
        timer.finish_pass(&mut enc0, Some(slot0));
        let sub0 = gpu.queue().submit(Some(enc0.finish()));
        gpu.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub0),
                timeout: None,
            })
            .unwrap();
        assert!(timer.collect_ready().is_empty());

        // Piggyback slot 0's resolve onto a second encoder, then drop that encoder unsubmitted.
        let slot1 = timer.try_begin_slot().expect("slot 1 available");
        {
            let mut enc1 = gpu.device().create_command_encoder(&Default::default());
            work.dispatch(&mut enc1, Some(timer.compute_timestamp_writes(slot1)));
            timer.finish_pass(&mut enc1, Some(slot1));
            // Drop `enc1` without submitting.
        }
        assert!(timer.collect_ready().is_empty());
        // Slot 0 must remain recoverable and flush with its real pass duration.
        let samples = timer.flush_ready();
        assert_eq!(samples.len(), 1);
        assert!(samples[0].is_finite() && samples[0] >= 0.0);
        assert!(!timer.has_in_flight());
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }

    #[test]
    fn gpu_pass_timer_flush_ready_drains_in_flight_deferred_pass_without_prior_wait() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = capture_uncaptured_errors(gpu.device());
        let Some(mut timer) = GpuPassTimer::<4>::new_with_deferred_resolve(
            &gpu,
            GpuPassKind::YuvConvert,
            "deferred_direct_flush",
            true,
        ) else {
            return;
        };
        let work = NonEmptyCompute::new(gpu.device());
        let slot = timer.try_begin_slot().expect("slot 0 available");
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        work.dispatch(&mut enc, Some(timer.compute_timestamp_writes(slot)));
        timer.finish_pass(&mut enc, Some(slot));
        let _sub = gpu.queue().submit(Some(enc.finish()));
        // Flush immediately without a caller-side `device.poll(Wait)`.
        let samples = timer.flush_ready();
        assert_eq!(samples.len(), 1);
        assert!(samples[0].is_finite() && samples[0] >= 0.0);
        assert!(!timer.has_in_flight());
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }

    #[test]
    fn gpu_pass_timer_recovers_unsubmitted_command_buffer_without_unmap() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = capture_uncaptured_errors(gpu.device());
        for deferred in [false, true] {
            let Some(mut timer) = GpuPassTimer::<2>::new_with_deferred_resolve(
                &gpu,
                GpuPassKind::YuvConvert,
                "unsubmitted",
                deferred,
            ) else {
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
                timer.finish_pass(&mut enc, Some(slot));
                // Drop `enc` without calling `queue.submit`.
            }
            assert!(timer.collect_ready().is_empty());
            assert!(!timer.has_in_flight());
            assert!(timer.try_begin_slot().is_some());
            let _ = gpu.device().poll(wgpu::PollType::Poll);
        }
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }

    #[test]
    fn gpu_pass_timer_cancelled_map_does_not_trigger_second_unmap_error() {
        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = capture_uncaptured_errors(gpu.device());
        let Some(mut timer) = GpuPassTimer::<1>::new_with_deferred_resolve(
            &gpu,
            GpuPassKind::YuvConvert,
            "cancelled",
            false,
        ) else {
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
        for deferred in [false, true] {
            let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
                return;
            };
            let errors = capture_uncaptured_errors(gpu.device());
            let Some(mut timer) = GpuPassTimer::<2>::new_with_deferred_resolve(
                &gpu,
                GpuPassKind::Stitch,
                "destroyed",
                deferred,
            ) else {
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
            timer.finish_pass(&mut enc, Some(slot));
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
            assert!(timer.flush_ready().is_empty());
            assert!(timer.try_begin_slot().is_none());
            assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
        }
    }
}
