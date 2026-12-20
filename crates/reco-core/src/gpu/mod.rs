//! GPU render targets, lookahead memory budgeting, readback, and delivery utilities.

pub use reco_interop::gpu::{GpuContext, GpuError, SurfaceInfo};

#[cfg(feature = "profiling")]
pub(crate) mod gpu_timestamps;
pub(crate) mod importer;
pub(crate) mod staging_ring;
pub mod yuv_converter;
pub mod yuv_stack_packer;

/// Output pixel format for the render target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    /// 8-bit RGBA, linear (typical for encoding).
    Rgba8Unorm,
    /// 8-bit RGBA, sRGB (typical for on-screen display).
    Rgba8UnormSrgb,
    /// 8-bit BGRA, sRGB (some surface formats on macOS/Windows).
    Bgra8UnormSrgb,
    /// Packed 10-bit RGB with 2-bit alpha (delivers P010).
    Rgb10a2Unorm,
}

impl From<OutputFormat> for wgpu::TextureFormat {
    fn from(fmt: OutputFormat) -> Self {
        match fmt {
            OutputFormat::Rgb10a2Unorm => Self::Rgb10a2Unorm,
            OutputFormat::Rgba8Unorm => Self::Rgba8Unorm,
            OutputFormat::Rgba8UnormSrgb => Self::Rgba8UnormSrgb,
            OutputFormat::Bgra8UnormSrgb => Self::Bgra8UnormSrgb,
        }
    }
}

/// Snapshot of the lookahead image-memory allowance for a [`GpuContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookaheadMemoryBudget {
    /// Usable byte allowance for retained lookahead frames (before subtracting decoder reserve).
    pub usable_bytes: usize,
    /// Driver-reported free GPU memory (or host-clamped headroom on unified memory) in bytes.
    pub reported_free_bytes: u64,
    /// Total GPU memory (or physical unified RAM on UMA devices) in bytes.
    pub total_bytes: u64,
    /// Whether this adapter shares unified CPU+GPU memory.
    pub unified_memory: bool,
    /// Raw platform memory snapshot preserved for exact resident-pool revalidation
    /// and separate packet-ring working-set admission.
    info: reco_interop::gpu::DeviceMemoryInfo,
}

/// Compute the lookahead image-memory budget for native GPU-resident frames.
///
/// Returns `Ok(None)` when the backend exposes no VRAM budget API (e.g. CPU
/// adapters), and `Err(...)` when a unified-memory adapter cannot read live
/// host RAM so callers fail closed instead of bypassing the combined guard.
pub fn lookahead_memory_budget(gpu: &GpuContext) -> Result<Option<LookaheadMemoryBudget>, String> {
    let Some(info) = gpu.device_memory_info() else {
        return Ok(None);
    };
    lookahead_memory_budget_from_info(info).map(Some)
}

fn lookahead_memory_budget_from_info(
    info: reco_interop::gpu::DeviceMemoryInfo,
) -> Result<LookaheadMemoryBudget, String> {
    let Some(usable_bytes) = crate::lookahead::lookahead_pool_allowance_bytes(info, 0) else {
        return Err(
            "unified-memory host RAM query failed; cannot compute safe lookahead budget".into(),
        );
    };
    let (reported_free_bytes, total_bytes, unified_memory) = match (info.unified_memory, info.host)
    {
        (Some(_), Some(host)) => {
            log::info!(
                "Unified memory lookahead budget: {:.2} GB (host {:.2}/{:.2} GB, GPU {:.2}/{:.2} GB{})",
                usable_bytes as f64 / 1e9,
                host.available_bytes as f64 / 1e9,
                host.total_bytes as f64 / 1e9,
                info.gpu_free_bytes as f64 / 1e9,
                info.gpu_budget_bytes as f64 / 1e9,
                host.commit_available_bytes
                    .map(|c| format!(", commit {:.2} GB avail", c as f64 / 1e9))
                    .unwrap_or_default(),
            );
            (
                info.gpu_free_bytes.min(host.available_bytes),
                host.total_bytes,
                true,
            )
        }
        _ => (info.gpu_free_bytes, info.gpu_budget_bytes, false),
    };
    Ok(LookaheadMemoryBudget {
        usable_bytes,
        reported_free_bytes,
        total_bytes,
        unified_memory,
        info,
    })
}

impl LookaheadMemoryBudget {
    /// Compute usable decoded lookahead pool bytes after crediting `resident_bytes`
    /// already allocated by a live lookahead pool on the same GPU and reserving
    /// `decoder_reserve` bytes for active hardware decoders, preserving every GPU
    /// and unified-memory host constraint identically to fresh admission.
    pub fn pool_allowance(&self, resident_bytes: usize, decoder_reserve: usize) -> usize {
        let adjusted = self.info_with_resident(resident_bytes);
        crate::lookahead::lookahead_pool_allowance_bytes(adjusted, decoder_reserve).unwrap_or(0)
    }

    /// Evaluate combined working-set headroom for dual-cursor compressed packet-ring
    /// execution independently of decoded-pool retention fractions.
    pub(crate) fn packet_ring_headroom(
        &self,
        dual_decoder_reserve: usize,
        staging_bytes: usize,
    ) -> crate::lookahead::PacketRingHeadroom {
        crate::lookahead::packet_ring_working_set_headroom(
            self.info,
            dual_decoder_reserve,
            staging_bytes,
        )
    }

    /// Driver-reported total GPU memory budget in bytes (distinct from host RAM on UMA).
    pub(crate) fn gpu_budget_bytes(&self) -> u64 {
        self.info.gpu_budget_bytes
    }

    fn info_with_resident(&self, resident_bytes: usize) -> reco_interop::gpu::DeviceMemoryInfo {
        if resident_bytes == 0 {
            return self.info;
        }
        let add = resident_bytes as u64;
        let mut adjusted = self.info;
        adjusted.gpu_free_bytes = adjusted
            .gpu_free_bytes
            .saturating_add(add)
            .min(adjusted.gpu_budget_bytes);
        if adjusted.unified_memory.is_some()
            && let Some(host) = adjusted.host.as_mut()
        {
            host.available_bytes = host
                .available_bytes
                .saturating_add(add)
                .min(host.total_bytes);
            if let Some(commit) = host.commit_available_bytes.as_mut() {
                *commit = commit.saturating_add(add);
            }
        }
        adjusted
    }
}

/// Synchronously copy a non-packed 8-bit 4-channel texture into tightly packed RGBA bytes.
pub(crate) fn readback_rgba_sync(
    gpu: &GpuContext,
    source: &wgpu::Texture,
    render_commands: Option<wgpu::CommandBuffer>,
) -> Result<Vec<u8>, GpuError> {
    if source.format() == wgpu::TextureFormat::Rgb10a2Unorm {
        return Err(GpuError::BufferMapFailed(
            "RGBA byte readback cannot read packed Rgb10a2Unorm".into(),
        ));
    }
    let ((w, h), lim) = ((source.width(), source.height()), gpu.device().limits());
    let fail = |msg: String| GpuError::BufferMapFailed(msg);
    if w == 0 || h == 0 || w > lim.max_texture_dimension_2d || h > lim.max_texture_dimension_2d {
        return Err(fail(format!("invalid RGBA readback dimensions {w}x{h}")));
    }
    let row = w
        .checked_mul(4)
        .ok_or_else(|| fail(format!("readback overflow for {w}x{h}")))?;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = row
        .checked_add(align - 1)
        .ok_or_else(|| fail(format!("readback overflow for {w}x{h}")))?
        / align
        * align;
    let staging_size = u64::from(padded) * u64::from(h);
    if staging_size > lim.max_buffer_size {
        return Err(fail(format!(
            "readback needs {staging_size} bytes, limit is {}",
            lim.max_buffer_size
        )));
    }
    let output_len = usize::try_from(u64::from(row) * u64::from(h))
        .map_err(|_| fail(format!("readback overflow for {w}x{h}")))?;
    let staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("rgba_sync_readback"),
        size: staging_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device().create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        source.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        source.size(),
    );
    let copy = enc.finish();
    match render_commands {
        Some(render) => gpu.queue().submit([render, copy]),
        None => gpu.queue().submit([copy]),
    };
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| fail(e.to_string()))?;
    rx.recv()
        .map_err(|_| fail("map channel closed".into()))?
        .map_err(|e| fail(e.to_string()))?;
    let mapped = slice.get_mapped_range();
    let (stride, rb) = (padded as usize, row as usize);
    let mut output = vec![0u8; output_len];
    if stride == rb {
        output.copy_from_slice(&mapped[..output_len]);
    } else {
        for r in 0..h as usize {
            output[r * rb..(r + 1) * rb].copy_from_slice(&mapped[r * stride..r * stride + rb]);
        }
    }
    drop(mapped);
    staging.unmap();
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_gpu_context_and_missing_unified_host_memory() {
        use reco_interop::gpu::{DeviceMemoryInfo, HostMemory, UnifiedMemoryKind};

        assert!(
            lookahead_memory_budget_from_info(DeviceMemoryInfo {
                gpu_free_bytes: 12_000_000_000,
                gpu_budget_bytes: 12_700_000_000,
                unified_memory: Some(UnifiedMemoryKind::Apple),
                host: None,
            })
            .is_err()
        );
        // Revalidating a 3 GiB resident pool on a 16 GiB unified GPU (9 GiB remaining free
        // after allocating the pool) must preserve both the 25% (4 GiB) total cap and the
        // Apple 2 GiB host reserve / Metal headroom identically to fresh admission.
        const GIB: u64 = 1024 * 1024 * 1024;
        let apple = lookahead_memory_budget_from_info(DeviceMemoryInfo {
            gpu_free_bytes: 2 * GIB,
            gpu_budget_bytes: 12 * GIB,
            unified_memory: Some(UnifiedMemoryKind::Apple),
            host: Some(HostMemory {
                available_bytes: 9 * GIB,
                total_bytes: 16 * GIB,
                commit_available_bytes: None,
            }),
        })
        .unwrap();
        // Crediting 3 GiB raises GPU free from 2 -> 5 GiB (G = 4.5 GiB) and host avail from
        // 9 -> 12 GiB (H = 4 GiB), so pool_allowance(3 GiB, 2 GiB) = min(4.5, 4) - 2 = 2 GiB < 3 GiB.
        let allowance = apple.pool_allowance((3 * GIB) as usize, (2 * GIB) as usize);
        assert_eq!(allowance, (2 * GIB) as usize);
        assert!((3 * GIB) as usize > allowance);

        // Metal constraint stays enforced on revalidation when Metal free is tighter than host RAM.
        let metal_tight = lookahead_memory_budget_from_info(DeviceMemoryInfo {
            gpu_free_bytes: GIB,
            gpu_budget_bytes: 12 * GIB,
            unified_memory: Some(UnifiedMemoryKind::Apple),
            host: Some(HostMemory {
                available_bytes: 10 * GIB,
                total_bytes: 16 * GIB,
                commit_available_bytes: None,
            }),
        })
        .unwrap();
        // Crediting 1 GiB -> Metal free 2 GiB -> G = 1.5 GiB (< host cap 4 GiB).
        assert_eq!(
            metal_tight.pool_allowance(GIB as usize, 0),
            (GIB + 512 * 1024 * 1024) as usize
        );

        let Some(a) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let b = crate::stitch::test_support::gpu_or_skip().unwrap();
        assert!(a.instance() == b.instance() && a.device() == b.device() && a.queue() == b.queue());
    }
}
