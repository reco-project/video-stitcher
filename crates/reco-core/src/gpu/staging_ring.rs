//! Generic N-slot pipelined GPU-to-CPU staging ring.
//!
//! Overlaps the current frame's GPU submission with readback of the frame from
//! `N - 1` submissions ago (2 frames for `StagingRing<3>`), avoiding blocking
//! CPU-GPU stalls on the steady-state path while draining remaining frames in
//! FIFO order on flush.

use std::sync::mpsc::{self, TryRecvError};

use super::{GpuContext, GpuError};

/// Pipelined GPU-to-CPU readback ring with `N` staging buffers.
///
/// Write slot cycles `0 -> 1 -> ... -> N - 1 -> 0`. The first `N - 1` calls to
/// [`poll_ready`](Self::poll_ready) warm the ring and return `Ok(None)`; every
/// subsequent call maps and returns the oldest pending slot (`N - 1` frames old).
/// Call [`flush_next`](Self::flush_next) in a loop at end of stream to drain
/// the remaining in-flight frames in submission order.
pub(crate) struct StagingRing<const N: usize> {
    staging: [wgpu::Buffer; N],
    readback: [Vec<u8>; N],
    byte_len: usize,
    write_slot: usize,
    pending: usize,
}

impl<const N: usize> StagingRing<N> {
    /// Fixed structural readback latency in frames (`N - 1`).
    pub(crate) const LATENCY_FRAMES: u32 = {
        assert!(N >= 1, "StagingRing requires at least 1 staging slot");
        (N - 1) as u32
    };

    /// Allocate `N` host-mappable staging buffers and matching host readback vecs.
    pub(crate) fn new(device: &wgpu::Device, byte_len: usize, label_prefix: &str) -> Self {
        const {
            assert!(N >= 1, "StagingRing requires at least 1 staging slot");
        }
        assert!(byte_len > 0, "StagingRing byte_len must be non-zero");
        assert!(
            byte_len.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize),
            "StagingRing byte_len ({byte_len}) must be a multiple of {}",
            wgpu::COPY_BUFFER_ALIGNMENT
        );

        let staging = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label_prefix}_staging_{i}")),
                size: byte_len as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let readback = std::array::from_fn(|_| vec![0u8; byte_len]);

        Self {
            staging,
            readback,
            byte_len,
            write_slot: 0,
            pending: 0,
        }
    }

    /// Encode a copy from `src` (offset 0) into the next staging slot and advance the ring.
    ///
    /// Submit the command encoder to `gpu.queue()` before calling
    /// [`poll_ready`](Self::poll_ready) or [`flush_next`](Self::flush_next).
    pub(crate) fn enqueue_copy(&mut self, encoder: &mut wgpu::CommandEncoder, src: &wgpu::Buffer) {
        assert!(
            self.pending < N,
            "StagingRing full ({N} slots pending); drain before enqueuing another copy"
        );
        encoder.copy_buffer_to_buffer(
            src,
            0,
            &self.staging[self.write_slot],
            0,
            self.byte_len as u64,
        );
        self.write_slot = (self.write_slot + 1) % N;
        self.pending = (self.pending + 1).min(N);
    }

    /// Return the oldest pending frame once the ring is full (`N` slots enqueued).
    ///
    /// Returns `Ok(None)` during the `N - 1`-frame warmup. Uses a non-blocking
    /// device poll first and falls back to a blocking wait if the GPU has not
    /// yet finished the oldest submission.
    pub(crate) fn poll_ready(&mut self, gpu: &GpuContext) -> Result<Option<&[u8]>, GpuError> {
        if self.pending < N {
            return Ok(None);
        }
        self.read_oldest(gpu, false)
    }

    /// Drain one pending frame with a blocking wait, in FIFO submission order.
    ///
    /// Returns `Ok(None)` when no frames remain in flight.
    pub(crate) fn flush_next(&mut self, gpu: &GpuContext) -> Result<Option<&[u8]>, GpuError> {
        if self.pending == 0 {
            return Ok(None);
        }
        self.read_oldest(gpu, true)
    }

    fn read_oldest(&mut self, gpu: &GpuContext, blocking: bool) -> Result<Option<&[u8]>, GpuError> {
        let slot = (self.write_slot + N - self.pending) % N;
        let buffer = &self.staging[slot];
        let slice = buffer.slice(..);
        let (map_tx, map_rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = map_tx.send(result);
        });

        let map_result = if blocking {
            gpu.device()
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| GpuError::BufferMapFailed(e.to_string()))
                .and_then(|_| {
                    map_rx
                        .recv()
                        .map_err(|_| GpuError::BufferMapFailed("map channel closed".into()))?
                        .map_err(|e| GpuError::BufferMapFailed(e.to_string()))
                })
        } else {
            gpu.device()
                .poll(wgpu::PollType::Poll)
                .map_err(|e| GpuError::BufferMapFailed(e.to_string()))
                .and_then(|_| match map_rx.try_recv() {
                    Ok(res) => res.map_err(|e| GpuError::BufferMapFailed(e.to_string())),
                    Err(TryRecvError::Empty) => {
                        gpu.device()
                            .poll(wgpu::PollType::wait_indefinitely())
                            .map_err(|e| GpuError::BufferMapFailed(e.to_string()))?;
                        map_rx
                            .recv()
                            .map_err(|_| GpuError::BufferMapFailed("map channel closed".into()))?
                            .map_err(|e| GpuError::BufferMapFailed(e.to_string()))
                    }
                    Err(TryRecvError::Disconnected) => {
                        Err(GpuError::BufferMapFailed("map channel closed".into()))
                    }
                })
        };

        if let Err(err) = map_result {
            buffer.unmap();
            self.pending -= 1;
            return Err(err);
        }

        {
            let mapped = slice.get_mapped_range();
            self.readback[slot].copy_from_slice(&mapped);
        }
        buffer.unmap();
        self.pending -= 1;
        Ok(Some(&self.readback[slot]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn submit_pattern<const N: usize>(
        gpu: &GpuContext,
        src: &wgpu::Buffer,
        ring: &mut StagingRing<N>,
        byte: u8,
        len: usize,
    ) {
        gpu.queue().write_buffer(src, 0, &vec![byte; len]);
        let mut enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        ring.enqueue_copy(&mut enc, src);
        gpu.queue().submit(Some(enc.finish()));
    }

    #[test]
    fn triple_ring_preserves_fifo_order_across_wraps_and_repeated_flushes() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        assert_eq!(StagingRing::<3>::LATENCY_FRAMES, 2);
        let len = 64;
        let src = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("ring_test_src"),
            size: len as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut ring = StagingRing::<3>::new(gpu.device(), len, "test_ring");
        assert!(ring.flush_next(&gpu).unwrap().is_none());

        // Exercise 1-frame, 2-frame (warmup-only), and 10-frame (multi-wrap) sequences.
        for sequence in [
            &[11u8][..],
            &[21, 22][..],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10][..],
        ] {
            let mut got = Vec::new();
            for (idx, &val) in sequence.iter().enumerate() {
                submit_pattern(&gpu, &src, &mut ring, val, len);
                let ready = ring.poll_ready(&gpu).unwrap();
                if idx < 2 {
                    assert!(ready.is_none(), "warmup frame {idx} must return None");
                } else {
                    let bytes = ready.expect("steady-state frame");
                    assert!(bytes.iter().all(|&b| b == bytes[0]));
                    got.push(bytes[0]);
                }
            }
            while let Some(bytes) = ring.flush_next(&gpu).unwrap() {
                assert!(bytes.iter().all(|&b| b == bytes[0]));
                got.push(bytes[0]);
            }
            assert_eq!(got, sequence);
            assert!(ring.flush_next(&gpu).unwrap().is_none());
        }

        // Dropping with in-flight copies pending must not panic or hang.
        submit_pattern(&gpu, &src, &mut ring, 99, len);
        submit_pattern(&gpu, &src, &mut ring, 100, len);
        drop(ring);
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    #[test]
    fn single_slot_ring_has_zero_latency() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        assert_eq!(StagingRing::<1>::LATENCY_FRAMES, 0);
        let len = 32;
        let src = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("ring1_src"),
            size: len as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut ring = StagingRing::<1>::new(gpu.device(), len, "test_ring1");
        for val in [5u8, 42, 250] {
            submit_pattern(&gpu, &src, &mut ring, val, len);
            let bytes = ring.poll_ready(&gpu).unwrap().expect("immediate readback");
            assert!(bytes.iter().all(|&b| b == val));
        }
        assert!(ring.flush_next(&gpu).unwrap().is_none());
    }
}
