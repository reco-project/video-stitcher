//! Checked storage accounting, execution policy, and GPU/unified memory budgets for lookahead scheduling.

use std::fmt;
use std::str::FromStr;

/// Caller policy controlling how lookahead executes when `lookahead_frames > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LookaheadMode {
    /// Use in-memory buffering when it fits within the RAM/VRAM allowance; automatically
    /// fall back to two-pass execution when memory-constrained and the source can rewind.
    #[default]
    Auto,
    /// Require single-pass in-memory buffering; fail upfront if the requested window
    /// exceeds the retained-image allowance.
    InMemory,
    /// Always use two-pass execution (Pass 1 analysis, rewind, Pass 2 render) with O(1)
    /// pixel memory; fail upfront if the source is live or cannot rewind.
    TwoPass,
}

impl LookaheadMode {
    /// Canonical lowercase CLI/config token for this mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::InMemory => "in-memory",
            Self::TwoPass => "two-pass",
        }
    }
}

impl fmt::Display for LookaheadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LookaheadMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "in-memory" | "in_memory" | "memory" => Ok(Self::InMemory),
            "two-pass" | "two_pass" | "twopass" => Ok(Self::TwoPass),
            other => Err(format!(
                "invalid lookahead mode '{other}' (expected auto, in-memory, or two-pass)"
            )),
        }
    }
}

/// Active lookahead execution strategy resolved for a session run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LookaheadStrategy {
    /// Lookahead disabled (`lookahead_frames == 0`).
    #[default]
    Disabled,
    /// Single-pass lookahead retaining `N + 1` decoded frame sets in RAM or VRAM.
    InMemory,
    /// Two-pass lookahead: Pass 1 decodes for AI tracking/panning with O(1) pixel
    /// memory, rewinds the source, and Pass 2 decodes for stitching and encoding.
    TwoPass,
}

impl LookaheadStrategy {
    /// Canonical snake_case label for logs, telemetry, and reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::InMemory => "in_memory",
            Self::TwoPass => "two_pass",
        }
    }
}

impl fmt::Display for LookaheadStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub(crate) fn pool_slots(frames: usize) -> Result<usize, String> {
    if frames == 0 {
        return Ok(2);
    }
    frames
        .checked_add(1)
        .ok_or_else(|| "lookahead pool capacity overflow".into())
}

pub(crate) fn image_bytes(sizes: &[(u32, u32)], bytes_per_sample: usize) -> Result<usize, String> {
    sizes.iter().try_fold(0usize, |total, &(w, h)| {
        single_image_bytes(w, h, bytes_per_sample)?
            .checked_add(total)
            .ok_or_else(|| "lookahead image byte size overflow".into())
    })
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn image_bytes_per_camera(
    sizes: &[(u32, u32)],
    bytes_per_sample: &[usize],
) -> Result<usize, String> {
    if sizes.len() != bytes_per_sample.len() {
        return Err(format!(
            "camera format count ({}) does not match stream count ({})",
            bytes_per_sample.len(),
            sizes.len()
        ));
    }
    sizes
        .iter()
        .zip(bytes_per_sample)
        .try_fold(0usize, |total, (&(w, h), &bps)| {
            single_image_bytes(w, h, bps)?
                .checked_add(total)
                .ok_or_else(|| "lookahead image byte size overflow".into())
        })
}

fn single_image_bytes(w: u32, h: u32, bytes_per_sample: usize) -> Result<usize, String> {
    let y = (w as usize).checked_mul(h as usize);
    let uv = (w as usize / 2)
        .checked_mul(h as usize / 2)
        .and_then(|n| n.checked_mul(2));
    y.zip(uv)
        .and_then(|(y, uv)| y.checked_add(uv))
        .and_then(|n| n.checked_mul(bytes_per_sample))
        .ok_or_else(|| "lookahead image byte size overflow".into())
}

pub(crate) fn max_frames(per_slot: usize, budget: usize) -> usize {
    if per_slot == 0 {
        0
    } else {
        (budget / per_slot).saturating_sub(1)
    }
}

#[cfg(feature = "gpu")]
pub(crate) const DISCRETE_BUDGET_FRACTION: f64 = 0.70;
#[cfg(feature = "gpu")]
pub(crate) const DISCRETE_FREE_RESERVE_BYTES: u64 = 512 * 1024 * 1024;
#[cfg(feature = "gpu")]
pub(crate) const UNIFIED_TOTAL_BUDGET_FRACTION: f64 = 0.25;
#[cfg(feature = "gpu")]
pub(crate) const UNIFIED_AVAILABLE_BUDGET_FRACTION: f64 = 0.50;
#[cfg(feature = "gpu")]
pub(crate) const APPLE_UNIFIED_HOST_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
#[cfg(feature = "gpu")]
pub(crate) const STANDARD_UNIFIED_HOST_RESERVE_BYTES: u64 = 1024 * 1024 * 1024;
#[cfg(feature = "gpu")]
pub(crate) const COMMIT_FREE_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// Remaining safe GPU working-set headroom:
/// `G = min(0.70 * gpu_budget, gpu_free - 512 MiB)`.
#[cfg(feature = "gpu")]
pub(crate) fn gpu_headroom_bytes(gpu_free: u64, gpu_budget: u64) -> u64 {
    let total_based = (gpu_budget as f64 * DISCRETE_BUDGET_FRACTION) as u64;
    gpu_free
        .saturating_sub(DISCRETE_FREE_RESERVE_BYTES)
        .min(total_based)
}

/// Safe combined host headroom for a unified-memory GPU (Windows/Linux UMA or Apple Silicon).
#[cfg(feature = "gpu")]
pub(crate) fn uma_host_headroom_bytes(
    kind: reco_interop::gpu::UnifiedMemoryKind,
    host: reco_interop::gpu::HostMemory,
) -> u64 {
    let commit_bound = host
        .commit_available_bytes
        .map_or(u64::MAX, |c| c.saturating_sub(COMMIT_FREE_RESERVE_BYTES));
    match kind {
        reco_interop::gpu::UnifiedMemoryKind::Standard => host
            .available_bytes
            .saturating_sub(STANDARD_UNIFIED_HOST_RESERVE_BYTES)
            .min(commit_bound),
        reco_interop::gpu::UnifiedMemoryKind::Apple => {
            ((host.available_bytes as f64 * UNIFIED_AVAILABLE_BUDGET_FRACTION) as u64)
                .min(
                    host.available_bytes
                        .saturating_sub(APPLE_UNIFIED_HOST_RESERVE_BYTES),
                )
                .min(commit_bound)
        }
    }
}

/// Compute the usable decoded lookahead pool allowance (`P`) given a normalized
/// [`DeviceMemoryInfo`] snapshot and active decoder working-set reserve (`D`).
///
/// Returns `None` when a unified-memory adapter is missing its host-RAM reading
/// so callers fail closed rather than silently bypassing the unified guard.
#[cfg(feature = "gpu")]
pub(crate) fn lookahead_pool_allowance_bytes(
    info: reco_interop::gpu::DeviceMemoryInfo,
    decoder_reserve: usize,
) -> Option<usize> {
    let g = gpu_headroom_bytes(info.gpu_free_bytes, info.gpu_budget_bytes);
    let d = decoder_reserve as u64;
    let pool_bytes = match info.unified_memory {
        None => g.saturating_sub(d),
        Some(kind @ reco_interop::gpu::UnifiedMemoryKind::Standard) => {
            let host = info.host?;
            let h = uma_host_headroom_bytes(kind, host);
            let total_cap = (host.total_bytes as f64 * UNIFIED_TOTAL_BUDGET_FRACTION) as u64;
            let avail_cap =
                (host.available_bytes as f64 * UNIFIED_AVAILABLE_BUDGET_FRACTION) as u64;
            total_cap
                .min(avail_cap)
                .min(g.saturating_sub(d))
                .min(h.saturating_sub(d))
        }
        Some(kind @ reco_interop::gpu::UnifiedMemoryKind::Apple) => {
            let host = info.host?;
            let h = uma_host_headroom_bytes(kind, host)
                .min((host.total_bytes as f64 * UNIFIED_TOTAL_BUDGET_FRACTION) as u64);
            g.min(h).saturating_sub(d)
        }
    };
    Some(usize::try_from(pool_bytes).unwrap_or(usize::MAX))
}

pub(crate) struct ImageBudget {
    retained: usize,
    limit: usize,
}

impl ImageBudget {
    pub(crate) fn new(limit: usize) -> Result<Self, String> {
        if limit == 0 {
            return Err("enabled lookahead requires a nonzero image-memory budget".into());
        }
        Ok(Self { retained: 0, limit })
    }

    pub(crate) fn retain(&mut self, bytes: usize) -> Result<(), String> {
        let required = self
            .retained
            .checked_add(bytes)
            .ok_or_else(|| "lookahead retained byte size overflow".to_string())?;
        if required > self.limit {
            return Err(format!(
                "lookahead image storage needs {required} bytes, exceeding its {} byte budget",
                self.limit
            ));
        }
        self.retained = required;
        Ok(())
    }

    pub(crate) fn release(&mut self, bytes: usize) {
        self.retained = self
            .retained
            .checked_sub(bytes)
            .expect("released unaccounted lookahead bytes");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu")]
    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn lookahead_sizes_budget_and_unified_vs_discrete_memory_policies() {
        assert_eq!((pool_slots(0).unwrap(), pool_slots(1).unwrap()), (2, 2));
        assert!(
            pool_slots(usize::MAX).is_err() && image_bytes(&[(u32::MAX, u32::MAX)], 2).is_err()
        );
        assert_eq!(
            image_bytes(&[(128, 96), (256, 192)], 1).unwrap(),
            (128 * 96 + 256 * 192) * 3 / 2
        );
        assert_eq!(
            image_bytes(&[(128, 96), (256, 192)], 2).unwrap(),
            (128 * 96 + 256 * 192) * 3
        );
        assert_eq!(
            image_bytes_per_camera(&[(128, 96), (256, 192)], &[2, 1]).unwrap(),
            (128 * 96) * 3 + (256 * 192) * 3 / 2
        );
        assert!(image_bytes_per_camera(&[(128, 96), (256, 192)], &[2]).is_err());
        for n in [1, 10, 50] {
            let b = pool_slots(n).unwrap() * 7;
            assert_eq!((max_frames(7, b), max_frames(7, b - 1)), (n, n - 1));
        }
        assert!(ImageBudget::new(0).is_err());
        let mut b = ImageBudget::new(20).unwrap();
        b.retain(12).unwrap();
        assert!(b.retain(9).is_err() && b.retain(usize::MAX).is_err());
        b.retain(8).unwrap();
        b.release(20);
        assert_eq!(b.retained, 0);

        #[cfg(feature = "gpu")]
        {
            use reco_interop::gpu::{DeviceMemoryInfo, HostMemory, UnifiedMemoryKind};

            let surface_8g = DeviceMemoryInfo {
                gpu_free_bytes: 3_980_000_000,
                gpu_budget_bytes: 4_070_000_000,
                unified_memory: Some(UnifiedMemoryKind::Standard),
                host: Some(HostMemory {
                    available_bytes: 4_200_000_000,
                    total_bytes: 8_000_000_000,
                    commit_available_bytes: Some(5_000_000_000),
                }),
            };
            let p_surface = lookahead_pool_allowance_bytes(surface_8g, 770_000_000).unwrap();
            assert!(
                (1_950_000_000..=2_050_000_000).contains(&p_surface),
                "unexpected Surface 8 GB pool allowance: {p_surface}"
            );
            let surface_tight = DeviceMemoryInfo {
                host: Some(HostMemory {
                    available_bytes: 1_500_000_000,
                    total_bytes: 8_000_000_000,
                    commit_available_bytes: Some(2_000_000_000),
                }),
                ..surface_8g
            };
            assert_eq!(
                lookahead_pool_allowance_bytes(surface_tight, 770_000_000).unwrap(),
                0
            );
            assert!(
                lookahead_pool_allowance_bytes(
                    DeviceMemoryInfo {
                        host: None,
                        ..surface_8g
                    },
                    0
                )
                .is_none()
            );

            let apple = |gpu_free, gpu_budget, host_avail, host_total| DeviceMemoryInfo {
                gpu_free_bytes: gpu_free,
                gpu_budget_bytes: gpu_budget,
                unified_memory: Some(UnifiedMemoryKind::Apple),
                host: Some(HostMemory {
                    available_bytes: host_avail,
                    total_bytes: host_total,
                    commit_available_bytes: None,
                }),
            };
            let per_8k = image_bytes(&[(7680, 4320); 2], 2).unwrap();
            let typ16 = lookahead_pool_allowance_bytes(
                apple(12_500_000_000, 12_700_000_000, 6 * GIB, 16 * GIB),
                0,
            )
            .unwrap();
            let idle16 = lookahead_pool_allowance_bytes(
                apple(12_500_000_000, 12_700_000_000, 10 * GIB, 16 * GIB),
                0,
            )
            .unwrap();
            assert_eq!(
                (
                    per_8k,
                    typ16,
                    idle16,
                    max_frames(per_8k, typ16),
                    max_frames(per_8k, idle16)
                ),
                (199_065_600, (3 * GIB) as usize, (4 * GIB) as usize, 15, 20)
            );
            assert_eq!(
                lookahead_pool_allowance_bytes(
                    apple(12_500_000_000, 12_700_000_000, 2 * GIB, 16 * GIB),
                    0
                )
                .unwrap(),
                0
            );
            let discrete = |free, total| DeviceMemoryInfo {
                gpu_free_bytes: free,
                gpu_budget_bytes: total,
                unified_memory: None,
                host: None,
            };
            let disc16 = lookahead_pool_allowance_bytes(discrete(14 * GIB, 16 * GIB), 0).unwrap();
            assert!(disc16 == (16.0 * GIB as f64 * 0.70) as usize && disc16 > idle16 * 2);
            assert_eq!(
                lookahead_pool_allowance_bytes(discrete(0, 5_520_000_000), 0).unwrap(),
                0
            );
            assert_eq!(
                lookahead_pool_allowance_bytes(discrete(DISCRETE_FREE_RESERVE_BYTES, 12 * GIB), 0)
                    .unwrap(),
                0
            );
            assert_eq!(
                lookahead_pool_allowance_bytes(discrete(GIB, 12 * GIB), 0).unwrap(),
                (GIB - DISCRETE_FREE_RESERVE_BYTES) as usize
            );
            assert_eq!(
                lookahead_pool_allowance_bytes(discrete(4 * GIB, 0), 0).unwrap(),
                0
            );
            assert_eq!(
                lookahead_pool_allowance_bytes(discrete(20 * GIB, 12 * GIB), 0).unwrap(),
                (12.0 * GIB as f64 * DISCRETE_BUDGET_FRACTION) as usize
            );
        }

        // Mode parsing/display and strategy labels.
        for (raw, mode) in [
            ("auto", LookaheadMode::Auto),
            ("in-memory", LookaheadMode::InMemory),
            ("in_memory", LookaheadMode::InMemory),
            ("memory", LookaheadMode::InMemory),
            ("two-pass", LookaheadMode::TwoPass),
            ("two_pass", LookaheadMode::TwoPass),
        ] {
            assert_eq!(raw.parse::<LookaheadMode>().unwrap(), mode);
        }
        assert!("bogus".parse::<LookaheadMode>().is_err());
        assert_eq!(LookaheadMode::Auto.to_string(), "auto");
        assert_eq!(LookaheadMode::InMemory.to_string(), "in-memory");
        assert_eq!(LookaheadMode::TwoPass.to_string(), "two-pass");
        assert_eq!(LookaheadStrategy::Disabled.to_string(), "disabled");
        assert_eq!(LookaheadStrategy::InMemory.to_string(), "in_memory");
        assert_eq!(LookaheadStrategy::TwoPass.to_string(), "two_pass");
    }
}
