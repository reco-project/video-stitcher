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
    /// Usable byte allowance for retained lookahead frames.
    pub usable_bytes: usize,
    /// Driver-reported free GPU memory (or host-clamped headroom on unified memory) in bytes.
    pub reported_free_bytes: u64,
    /// Total GPU memory (or physical unified RAM on Apple Silicon) in bytes.
    pub total_bytes: u64,
    /// Whether this adapter shares unified CPU+GPU memory.
    pub unified_memory: bool,
}

/// Compute the lookahead image-memory budget for native GPU-resident frames.
pub fn lookahead_memory_budget(gpu: &GpuContext) -> Option<LookaheadMemoryBudget> {
    lookahead_memory_budget_from_info(gpu.device_memory_info()?)
}

fn lookahead_memory_budget_from_info(
    info: reco_interop::gpu::DeviceMemoryInfo,
) -> Option<LookaheadMemoryBudget> {
    match info {
        reco_interop::gpu::DeviceMemoryInfo::AppleUnified {
            metal_free_bytes,
            metal_total_bytes,
            host_memory,
        } => {
            let Some((host_available, host_total)) = host_memory else {
                log::warn!(
                    "Unified memory host-RAM query failed; skipping Metal working-set budget"
                );
                return None;
            };
            let usable_bytes = crate::lookahead::unified_memory_budget_bytes(
                metal_free_bytes,
                metal_total_bytes,
                host_available,
                host_total,
            );
            log::info!(
                "Unified memory lookahead budget: {:.2} GB (host {:.2}/{:.2} GB, Metal {:.2}/{:.2} GB)",
                usable_bytes as f64 / 1e9,
                host_available as f64 / 1e9,
                host_total as f64 / 1e9,
                metal_free_bytes as f64 / 1e9,
                metal_total_bytes as f64 / 1e9,
            );
            Some(LookaheadMemoryBudget {
                usable_bytes,
                reported_free_bytes: metal_free_bytes.min(host_available),
                total_bytes: host_total,
                unified_memory: true,
            })
        }
        reco_interop::gpu::DeviceMemoryInfo::Discrete {
            free_bytes,
            total_bytes,
            unified_memory,
        } => {
            let usable_bytes = if unified_memory {
                crate::lookahead::unified_gpu_budget_bytes(free_bytes, total_bytes)
            } else {
                crate::lookahead::discrete_vram_budget_bytes(free_bytes, total_bytes)
            };
            Some(LookaheadMemoryBudget {
                usable_bytes,
                reported_free_bytes: free_bytes,
                total_bytes,
                unified_memory,
            })
        }
    }
}

impl LookaheadMemoryBudget {
    /// Recompute usable lookahead allowance after crediting `resident_bytes`
    /// already allocated by a live lookahead pool on the same GPU, preserving
    /// total-fraction caps identically to fresh admission.
    pub(crate) fn usable_with_resident(&self, resident_bytes: usize) -> usize {
        if resident_bytes == 0 {
            return self.usable_bytes;
        }
        let adjusted_free = self
            .reported_free_bytes
            .saturating_add(resident_bytes as u64)
            .min(self.total_bytes);
        if self.unified_memory {
            crate::lookahead::unified_gpu_budget_bytes(adjusted_free, self.total_bytes)
        } else {
            crate::lookahead::discrete_vram_budget_bytes(adjusted_free, self.total_bytes)
        }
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
        assert!(
            lookahead_memory_budget_from_info(reco_interop::gpu::DeviceMemoryInfo::AppleUnified {
                metal_free_bytes: 12_000_000_000,
                metal_total_bytes: 12_700_000_000,
                host_memory: None,
            })
            .is_none()
        );
        // Revalidating a 3 GiB resident pool on a 16 GiB unified GPU (9 GiB remaining free
        // after allocating the pool) must still enforce the 25% (4 GiB) total cap: 3 GiB pool
        // plus 2 GiB decoder reserve exceeds 4 GiB.
        const GIB: u64 = 1024 * 1024 * 1024;
        let igpu =
            lookahead_memory_budget_from_info(reco_interop::gpu::DeviceMemoryInfo::Discrete {
                free_bytes: 9 * GIB,
                total_bytes: 16 * GIB,
                unified_memory: true,
            })
            .unwrap();
        let usable = igpu.usable_with_resident((3 * GIB) as usize);
        assert_eq!(usable, (4 * GIB) as usize);
        assert!((3 * GIB) as usize > usable.saturating_sub((2 * GIB) as usize));
        let Some(a) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let b = crate::stitch::test_support::gpu_or_skip().unwrap();
        assert!(a.instance() == b.instance() && a.device() == b.device() && a.queue() == b.queue());
    }
}
