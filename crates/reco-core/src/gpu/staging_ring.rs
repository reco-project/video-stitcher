//! Generic N-slot pipelined GPU-to-CPU staging ring with FIFO drain.

use std::sync::mpsc::{self, TryRecvError};

use super::{GpuContext, GpuError};

pub(crate) struct StagingRing<const N: usize, M = ()> {
    staging: [wgpu::Buffer; N],
    /// Lazily populated only when the borrowed-slice readback API is used.
    readback: [Vec<u8>; N],
    meta: [Option<M>; N],
    submissions: [Option<wgpu::SubmissionIndex>; N],
    label_prefix: String,
    byte_len: usize,
    write_slot: usize,
    pending: usize,
}

impl<const N: usize, M> StagingRing<N, M> {
    pub(crate) const LATENCY_FRAMES: u32 = {
        assert!(N >= 1, "StagingRing requires at least 1 staging slot");
        (N - 1) as u32
    };

    fn create_staging_buffer(
        device: &wgpu::Device,
        byte_len: usize,
        label_prefix: &str,
        slot: usize,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label_prefix}_staging_{slot}")),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    pub(crate) fn new(device: &wgpu::Device, byte_len: usize, label_prefix: &str) -> Self {
        const {
            assert!(N >= 1, "StagingRing requires at least 1 staging slot");
        }
        assert!(byte_len > 0 && byte_len.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize));
        let staging =
            std::array::from_fn(|i| Self::create_staging_buffer(device, byte_len, label_prefix, i));
        Self {
            staging,
            readback: std::array::from_fn(|_| Vec::new()),
            meta: std::array::from_fn(|_| None),
            submissions: std::array::from_fn(|_| None),
            label_prefix: label_prefix.to_owned(),
            byte_len,
            write_slot: 0,
            pending: 0,
        }
    }

    pub(crate) fn enqueue_copy(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        meta: M,
    ) {
        assert!(self.pending < N, "StagingRing full ({N} slots pending)");
        encoder.copy_buffer_to_buffer(
            src,
            0,
            &self.staging[self.write_slot],
            0,
            self.byte_len as u64,
        );
        self.meta[self.write_slot] = Some(meta);
        self.submissions[self.write_slot] = None;
        self.write_slot = (self.write_slot + 1) % N;
        self.pending = (self.pending + 1).min(N);
    }

    /// Record the queue submission index for the most recently enqueued copy so
    /// readback waits only for that slot's GPU work instead of draining newer frames.
    pub(crate) fn record_submission(&mut self, submission: wgpu::SubmissionIndex) {
        assert!(self.pending > 0, "record_submission with no pending copy");
        let slot = (self.write_slot + N - 1) % N;
        self.submissions[slot] = Some(submission);
    }

    pub(crate) fn poll_ready(&mut self, gpu: &GpuContext) -> Result<Option<(&[u8], M)>, GpuError> {
        if self.pending < N {
            Ok(None)
        } else {
            self.read_oldest(gpu, false)
        }
    }

    pub(crate) fn flush_next(&mut self, gpu: &GpuContext) -> Result<Option<(&[u8], M)>, GpuError> {
        if self.pending == 0 {
            Ok(None)
        } else {
            self.read_oldest(gpu, true)
        }
    }

    /// Poll the oldest slot when the ring is full, copying directly into a caller-supplied
    /// buffer to avoid an extra host-to-host frame copy.
    pub(crate) fn poll_ready_into(
        &mut self,
        gpu: &GpuContext,
        make_buf: impl FnOnce(usize) -> Vec<u8>,
    ) -> Result<Option<(Vec<u8>, M)>, GpuError> {
        if self.pending < N {
            Ok(None)
        } else {
            self.read_oldest_into(gpu, false, make_buf)
        }
    }

    /// Blocking drain of the oldest slot directly into a caller-supplied buffer.
    pub(crate) fn flush_next_into(
        &mut self,
        gpu: &GpuContext,
        make_buf: impl FnOnce(usize) -> Vec<u8>,
    ) -> Result<Option<(Vec<u8>, M)>, GpuError> {
        if self.pending == 0 {
            Ok(None)
        } else {
            self.read_oldest_into(gpu, true, make_buf)
        }
    }

    pub(crate) fn discard_pending(&mut self) {
        for slot in &mut self.meta {
            *slot = None;
        }
        for sub in &mut self.submissions {
            *sub = None;
        }
        self.pending = 0;
    }

    fn read_oldest(
        &mut self,
        gpu: &GpuContext,
        blocking: bool,
    ) -> Result<Option<(&[u8], M)>, GpuError> {
        let Some((slot, meta)) = self.map_and_copy_oldest(gpu, blocking, |mapped, slot, rb| {
            rb[slot].resize(mapped.len(), 0);
            rb[slot].copy_from_slice(mapped);
            slot
        })?
        else {
            return Ok(None);
        };
        Ok(Some((&self.readback[slot], meta)))
    }

    fn read_oldest_into(
        &mut self,
        gpu: &GpuContext,
        blocking: bool,
        make_buf: impl FnOnce(usize) -> Vec<u8>,
    ) -> Result<Option<(Vec<u8>, M)>, GpuError> {
        self.map_and_copy_oldest(gpu, blocking, |mapped, _, _| {
            let mut dst = make_buf(mapped.len());
            dst.resize(mapped.len(), 0);
            dst.copy_from_slice(mapped);
            dst
        })
    }

    fn map_and_copy_oldest<R>(
        &mut self,
        gpu: &GpuContext,
        blocking: bool,
        copy: impl FnOnce(&[u8], usize, &mut [Vec<u8>; N]) -> R,
    ) -> Result<Option<(R, M)>, GpuError> {
        enum MapFailure {
            Completed(String),
            PollFailed(String),
        }

        let slot = (self.write_slot + N - self.pending) % N;
        let submission = self.submissions[slot].take();
        if gpu.is_device_lost() {
            self.meta[slot] = None;
            self.pending -= 1;
            return Err(GpuError::BufferMapFailed("GPU device lost".into()));
        }
        let (tx, rx) = mpsc::sync_channel(1);
        let map_result = {
            crate::profile_scope!("staging_gpu_wait");
            self.staging[slot]
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });

            let poll_type = match submission {
                Some(index) => wgpu::PollType::Wait {
                    submission_index: Some(index),
                    timeout: None,
                },
                None => wgpu::PollType::wait_indefinitely(),
            };
            let wait_recv = || -> Result<(), MapFailure> {
                gpu.device()
                    .poll(poll_type)
                    .map_err(|e| MapFailure::PollFailed(e.to_string()))?;
                rx.recv()
                    .map_err(|_| MapFailure::Completed("map channel closed".into()))?
                    .map_err(|e| MapFailure::Completed(e.to_string()))
            };
            if blocking {
                wait_recv()
            } else {
                gpu.device()
                    .poll(wgpu::PollType::Poll)
                    .map_err(|e| MapFailure::PollFailed(e.to_string()))
                    .and_then(|_| match rx.try_recv() {
                        Ok(Ok(())) => Ok(()),
                        Ok(Err(e)) => Err(MapFailure::Completed(e.to_string())),
                        Err(TryRecvError::Empty) => wait_recv(),
                        Err(TryRecvError::Disconnected) => {
                            Err(MapFailure::Completed("map channel closed".into()))
                        }
                    })
            }
        };
        if let Err(failure) = map_result {
            let msg = match failure {
                MapFailure::Completed(msg) => msg,
                MapFailure::PollFailed(msg) => {
                    // Cancel/unmap only while Waiting (`Empty`) or Active (`Ok(Ok(()))`)
                    // on a live device; a completed `Err`, closed channel, or lost device
                    // leaves the buffer Idle/destroyed in wgpu.
                    if !gpu.is_device_lost()
                        && matches!(rx.try_recv(), Err(TryRecvError::Empty) | Ok(Ok(())))
                    {
                        self.staging[slot].unmap();
                    }
                    msg
                }
            };
            if !gpu.is_device_lost() {
                // A failed `map_async` in wgpu 28 can leave `wgpu-core` Idle while
                // the frontend `map_context` stays populated; recreate the slot's
                // staging buffer so reusing the slot cannot panic with `Buffer is already mapped`.
                self.staging[slot] = Self::create_staging_buffer(
                    gpu.device(),
                    self.byte_len,
                    &self.label_prefix,
                    slot,
                );
            }
            self.meta[slot] = None;
            self.pending -= 1;
            return Err(GpuError::BufferMapFailed(msg));
        }
        if gpu.is_device_lost() {
            self.meta[slot] = None;
            self.pending -= 1;
            return Err(GpuError::BufferMapFailed("GPU device lost".into()));
        }
        let result = {
            crate::profile_scope!("staging_pcie_memcpy");
            let mapped = self.staging[slot].slice(..).get_mapped_range();
            let out = copy(&mapped, slot, &mut self.readback);
            drop(mapped);
            if !gpu.is_device_lost() {
                self.staging[slot].unmap();
            }
            out
        };
        let meta = self.meta[slot].take().expect("staging slot metadata");
        self.pending -= 1;
        Ok(Some((result, meta)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_ring_fifo_wraps_single_slot_and_drop_safety() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        assert_eq!(
            (
                StagingRing::<3>::LATENCY_FRAMES,
                StagingRing::<1>::LATENCY_FRAMES
            ),
            (2, 0)
        );
        let len = 64usize;
        let src = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: len as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let submit = |ring: &mut dyn FnMut(&mut wgpu::CommandEncoder), val: u8| {
            gpu.queue().write_buffer(&src, 0, &vec![val; len]);
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            ring(&mut enc);
            gpu.queue().submit(Some(enc.finish()));
        };
        let mut ring = StagingRing::<3, u8>::new(gpu.device(), len, "r3");
        assert!(ring.flush_next(&gpu).unwrap().is_none());
        for seq in [
            &[11u8][..],
            &[21, 22][..],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10][..],
        ] {
            let mut got = Vec::new();
            for (idx, &val) in seq.iter().enumerate() {
                submit(&mut |e| ring.enqueue_copy(e, &src, val), val);
                let ready = ring.poll_ready(&gpu).unwrap();
                if idx < 2 {
                    assert!(ready.is_none());
                } else {
                    let (b, meta) = ready.unwrap();
                    assert!(b.iter().all(|&x| x == meta));
                    got.push(b[0]);
                }
            }
            while let Some((b, meta)) = ring.flush_next(&gpu).unwrap() {
                assert!(b.iter().all(|&x| x == meta));
                got.push(b[0]);
            }
            assert!(got == seq && ring.flush_next(&gpu).unwrap().is_none());
        }
        submit(&mut |e| ring.enqueue_copy(e, &src, 99), 99);
        drop(ring);
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();

        let mut r1 = StagingRing::<1, u8>::new(gpu.device(), len, "r1");
        for val in [5u8, 42, 250] {
            submit(&mut |e| r1.enqueue_copy(e, &src, val), val);
            let (b, meta) = r1.poll_ready(&gpu).unwrap().unwrap();
            assert_eq!(meta, val);
            assert!(b.iter().all(|&b| b == val));
        }
        assert!(r1.flush_next(&gpu).unwrap().is_none());

        // Owned `_into` path with per-slot submission indices: keeps internal readback
        // buffers lazily empty and writes directly into caller-supplied recycled storage.
        let mut r_into = StagingRing::<3, u8>::new(gpu.device(), len, "r_into");
        let mut pool = vec![vec![0u8; len]; 2];
        let mut got = Vec::new();
        let seq = [7u8, 13, 29, 53, 89];
        for (idx, &val) in seq.iter().enumerate() {
            gpu.queue().write_buffer(&src, 0, &vec![val; len]);
            let mut enc = gpu.device().create_command_encoder(&Default::default());
            r_into.enqueue_copy(&mut enc, &src, val);
            let sub = gpu.queue().submit(Some(enc.finish()));
            r_into.record_submission(sub);
            let ready = r_into
                .poll_ready_into(&gpu, |n| pool.pop().unwrap_or_else(|| vec![0u8; n]))
                .unwrap();
            if idx < 2 {
                assert!(ready.is_none());
            } else {
                let (buf, meta) = ready.unwrap();
                assert!(buf.iter().all(|&x| x == meta));
                got.push(buf[0]);
                pool.push(buf);
            }
        }
        while let Some((buf, meta)) = r_into
            .flush_next_into(&gpu, |n| pool.pop().unwrap_or_else(|| vec![0u8; n]))
            .unwrap()
        {
            assert!(buf.iter().all(|&x| x == meta));
            got.push(buf[0]);
            pool.push(buf);
        }
        assert_eq!(got, seq);
        assert!(r_into.readback.iter().all(Vec::is_empty));
    }

    #[test]
    fn failed_mapping_replaces_slot_buffer_so_retry_succeeds() {
        use std::sync::{Arc, Mutex};

        let Some(gpu) = crate::stitch::test_support::gpu_dedicated_device() else {
            return;
        };
        let errors = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&errors);
        gpu.device().on_uncaptured_error(Arc::new(move |err| {
            sink.lock().unwrap().push(err.to_string());
        }));

        let len = 64usize;
        let src = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_ring_poison_src"),
            size: len as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut ring = StagingRing::<1, u8>::new(gpu.device(), len, "poison");

        gpu.queue().write_buffer(&src, 0, &vec![11u8; len]);
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        ring.enqueue_copy(&mut enc, &src, 11);
        let sub = gpu.queue().submit(Some(enc.finish()));
        ring.record_submission(sub);

        let poisoned = ring.staging[0].clone();
        {
            // Induce a backend mapping failure while the device stays alive: wgpu's frontend
            // populates `map_context` before `wgpu-core` fails the map and delivers `Err`.
            let _scope = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
            ring.staging[0].destroy();
            let err = ring.poll_ready(&gpu);
            assert!(
                matches!(err, Err(GpuError::BufferMapFailed(_))),
                "expected BufferMapFailed on poisoned slot, got {err:?}"
            );
        }
        assert_ne!(
            ring.staging[0], poisoned,
            "failed mapping must replace the slot buffer instead of returning it to circulation"
        );
        assert_eq!(ring.pending, 0);

        // Retry outside the validation error scope: must succeed cleanly without panicking
        // with `Buffer is already mapped` and without uncaptured validation errors.
        gpu.queue().write_buffer(&src, 0, &vec![77u8; len]);
        let mut enc = gpu.device().create_command_encoder(&Default::default());
        ring.enqueue_copy(&mut enc, &src, 77);
        let sub = gpu.queue().submit(Some(enc.finish()));
        ring.record_submission(sub);
        let (bytes, meta) = ring.poll_ready(&gpu).unwrap().unwrap();
        assert_eq!(meta, 77);
        assert!(bytes.iter().all(|&b| b == 77));
        assert!(errors.lock().unwrap().is_empty(), "{errors:?}");
    }
}
