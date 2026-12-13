//! GPU render targets, lookahead memory budgeting, readback, and delivery utilities.
//!
//! [`GpuContext`], [`GpuError`], and [`SurfaceInfo`] are implemented in
//! `reco-interop` and re-exported here because they appear directly in
//! `reco-core`'s GPU session and pipeline signatures.

pub use reco_interop::gpu::{GpuContext, GpuError, SurfaceInfo};

pub(crate) mod importer;
pub(crate) mod staging_ring;
pub mod yuv_converter;
pub mod yuv_stack_packer;

/// Output pixel format for the render target.
///
/// Wraps the subset of [`wgpu::TextureFormat`] variants actually used by
/// the stitching pipeline. Headless consumers use this instead of depending
/// on `wgpu` directly. Windowed consumers that need the surface's native
/// format can pass a raw `wgpu::TextureFormat` via the re-export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    /// 8-bit RGBA, linear (typical for encoding).
    Rgba8Unorm,
    /// 8-bit RGBA, sRGB (typical for on-screen display).
    Rgba8UnormSrgb,
    /// 8-bit BGRA, sRGB (some surface formats on macOS/Windows).
    Bgra8UnormSrgb,
    /// Packed 10-bit RGB with 2-bit alpha. A session delivers P010 with this target.
    Rgb10a2Unorm,
}

impl From<OutputFormat> for wgpu::TextureFormat {
    fn from(fmt: OutputFormat) -> Self {
        match fmt {
            OutputFormat::Rgb10a2Unorm => wgpu::TextureFormat::Rgb10a2Unorm,
            OutputFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
            OutputFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            OutputFormat::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
        }
    }
}

/// Snapshot of the lookahead image-memory allowance for a [`GpuContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookaheadMemoryBudget {
    /// Usable byte allowance for retained lookahead frames.
    pub usable_bytes: usize,
    /// Driver-reported free GPU memory (or host-clamped headroom on unified
    /// memory) in bytes.
    pub reported_free_bytes: u64,
    /// Total GPU memory (or physical unified RAM on Apple Silicon) in bytes.
    pub total_bytes: u64,
    /// Whether this adapter shares unified CPU+GPU memory.
    pub unified_memory: bool,
}

/// Compute the lookahead image-memory budget for native GPU-resident
/// frames, accounting for unified CPU+GPU memory on Apple Silicon.
///
/// On discrete GPUs (Linux CUDA, Windows DX12, Intel Mac dGPUs), this
/// applies the dedicated-VRAM budget policy to the driver-reported memory.
/// On unified-memory Metal devices, Metal's `recommendedMaxWorkingSetSize`
/// does not reflect actual free system memory, so the budget is clamped
/// against live host free+reclaimable RAM (`host_statistics64`) and a
/// conservative share of physical RAM (`hw.memsize`), logging whenever
/// unified-memory limits tighten the budget below Metal's working set.
/// Returns `None` when no trustworthy budget query is available.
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
                    "Unified memory host-RAM query failed; refusing to trust Metal's \
                     {:.2} GB working-set limit as free system memory",
                    metal_total_bytes as f64 / 1e9,
                );
                return None;
            };
            let metal_only_budget =
                crate::lookahead::discrete_vram_budget_bytes(metal_free_bytes, metal_total_bytes);
            let usable_bytes = crate::lookahead::unified_memory_budget_bytes(
                metal_free_bytes,
                metal_total_bytes,
                host_available,
                host_total,
            );
            if usable_bytes == 0 {
                log::warn!(
                    "Unified memory lookahead budget clamped to 0 GB under memory pressure \
                     (host {:.2} GB available of {:.2} GB physical RAM; \
                     Metal working set {:.2} GB free of {:.2} GB)",
                    host_available as f64 / 1e9,
                    host_total as f64 / 1e9,
                    metal_free_bytes as f64 / 1e9,
                    metal_total_bytes as f64 / 1e9,
                );
            } else if usable_bytes < metal_only_budget {
                log::info!(
                    "Unified memory: clamping lookahead memory budget from {:.2} GB \
                     (Metal working set) to {:.2} GB (host {:.2} GB available of {:.2} GB \
                     physical RAM; Metal {:.2} GB free of {:.2} GB)",
                    metal_only_budget as f64 / 1e9,
                    usable_bytes as f64 / 1e9,
                    host_available as f64 / 1e9,
                    host_total as f64 / 1e9,
                    metal_free_bytes as f64 / 1e9,
                    metal_total_bytes as f64 / 1e9,
                );
            } else {
                log::info!(
                    "Unified memory lookahead budget: {:.2} GB \
                     (host {:.2} GB available of {:.2} GB physical RAM; \
                     Metal {:.2} GB free of {:.2} GB)",
                    usable_bytes as f64 / 1e9,
                    host_available as f64 / 1e9,
                    host_total as f64 / 1e9,
                    metal_free_bytes as f64 / 1e9,
                    metal_total_bytes as f64 / 1e9,
                );
            }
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
            let usable_bytes =
                crate::lookahead::discrete_vram_budget_bytes(free_bytes, total_bytes);
            Some(LookaheadMemoryBudget {
                usable_bytes,
                reported_free_bytes: free_bytes,
                total_bytes,
                unified_memory,
            })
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
    let width = source.width();
    let height = source.height();
    let limits = gpu.device().limits();
    if width == 0
        || height == 0
        || width > limits.max_texture_dimension_2d
        || height > limits.max_texture_dimension_2d
    {
        return Err(GpuError::BufferMapFailed(format!(
            "invalid RGBA readback dimensions {width}x{height}"
        )));
    }
    let bytes_per_row = width.checked_mul(4).ok_or_else(|| {
        GpuError::BufferMapFailed(format!("readback overflow for {width}x{height}"))
    })?;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = bytes_per_row.checked_add(align - 1).ok_or_else(|| {
        GpuError::BufferMapFailed(format!("readback overflow for {width}x{height}"))
    })? / align
        * align;
    let staging_size = u64::from(padded_bytes_per_row) * u64::from(height);
    if staging_size > limits.max_buffer_size {
        return Err(GpuError::BufferMapFailed(format!(
            "readback needs {staging_size} bytes, device limit is {}",
            limits.max_buffer_size
        )));
    }
    let output_len =
        usize::try_from(u64::from(bytes_per_row) * u64::from(height)).map_err(|_| {
            GpuError::BufferMapFailed(format!("readback overflow for {width}x{height}"))
        })?;

    let staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("rgba_sync_readback_staging"),
        size: staging_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rgba_sync_readback"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: source,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let copy_cmd = encoder.finish();
    match render_commands {
        Some(render_cmd) => gpu.queue().submit([render_cmd, copy_cmd]),
        None => gpu.queue().submit([copy_cmd]),
    };

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| GpuError::BufferMapFailed(e.to_string()))?;
    rx.recv()
        .map_err(|_| GpuError::BufferMapFailed("map channel closed".into()))?
        .map_err(|e| GpuError::BufferMapFailed(e.to_string()))?;

    let mapped = slice.get_mapped_range();
    let row_stride = padded_bytes_per_row as usize;
    let row_bytes = bytes_per_row as usize;
    let mut output = vec![0u8; output_len];
    if row_stride == row_bytes {
        output.copy_from_slice(&mapped[..output_len]);
    } else {
        for row in 0..height as usize {
            let src = row * row_stride;
            let dst = row * row_bytes;
            output[dst..dst + row_bytes].copy_from_slice(&mapped[src..src + row_bytes]);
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
    fn gpu_or_skip_shares_one_context_across_calls() {
        let Some(first) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let second = crate::stitch::test_support::gpu_or_skip()
            .expect("cached GPU context should remain available");
        assert_eq!(first.instance(), second.instance());
        assert_eq!(first.adapter(), second.adapter());
        assert_eq!(first.device(), second.device());
        assert_eq!(first.queue(), second.queue());
    }

    #[test]
    fn apple_unified_without_host_memory_returns_none() {
        let info = reco_interop::gpu::DeviceMemoryInfo::AppleUnified {
            metal_free_bytes: 12_000_000_000,
            metal_total_bytes: 12_700_000_000,
            host_memory: None,
        };
        assert!(lookahead_memory_budget_from_info(info).is_none());
    }
}
