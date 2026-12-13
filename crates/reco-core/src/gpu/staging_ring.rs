//! Generic N-slot pipelined GPU-to-CPU staging ring with FIFO drain.

use std::sync::mpsc::{self, TryRecvError};

use super::{GpuContext, GpuError};

pub(crate) struct StagingRing<const N: usize, M = ()> {
    staging: [wgpu::Buffer; N],
    readback: [Vec<u8>; N],
    meta: [Option<M>; N],
    byte_len: usize,
    write_slot: usize,
    pending: usize,
}

impl<const N: usize, M> StagingRing<N, M> {
    pub(crate) const LATENCY_FRAMES: u32 = {
        assert!(N >= 1, "StagingRing requires at least 1 staging slot");
        (N - 1) as u32
    };

    pub(crate) fn new(device: &wgpu::Device, byte_len: usize, label_prefix: &str) -> Self {
        const {
            assert!(N >= 1, "StagingRing requires at least 1 staging slot");
        }
        assert!(byte_len > 0 && byte_len.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize));
        let staging = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label_prefix}_staging_{i}")),
                size: byte_len as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        Self {
            staging,
            readback: std::array::from_fn(|_| vec![0u8; byte_len]),
            meta: std::array::from_fn(|_| None),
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
        self.write_slot = (self.write_slot + 1) % N;
        self.pending = (self.pending + 1).min(N);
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

    fn read_oldest(
        &mut self,
        gpu: &GpuContext,
        blocking: bool,
    ) -> Result<Option<(&[u8], M)>, GpuError> {
        let slot = (self.write_slot + N - self.pending) % N;
        let buffer = &self.staging[slot];
        let slice = buffer.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });

        let map_err = |e: String| GpuError::BufferMapFailed(e);
        let wait_recv = || -> Result<(), GpuError> {
            gpu.device()
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| map_err(e.to_string()))?;
            rx.recv()
                .map_err(|_| map_err("map channel closed".into()))?
                .map_err(|e| map_err(e.to_string()))
        };
        let map_result = if blocking {
            wait_recv()
        } else {
            gpu.device()
                .poll(wgpu::PollType::Poll)
                .map_err(|e| map_err(e.to_string()))
                .and_then(|_| match rx.try_recv() {
                    Ok(r) => r.map_err(|e| map_err(e.to_string())),
                    Err(TryRecvError::Empty) => wait_recv(),
                    Err(TryRecvError::Disconnected) => Err(map_err("map channel closed".into())),
                })
        };
        if let Err(err) = map_result {
            buffer.unmap();
            self.meta[slot] = None;
            self.pending -= 1;
            return Err(err);
        }
        self.readback[slot].copy_from_slice(&slice.get_mapped_range());
        buffer.unmap();
        let meta = self.meta[slot].take().expect("staging slot metadata");
        self.pending -= 1;
        Ok(Some((&self.readback[slot], meta)))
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
    }
}
