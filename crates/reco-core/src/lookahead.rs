//! Checked storage accounting, execution policy, and GPU/unified memory budgets for lookahead scheduling.

use std::fmt;
use std::str::FromStr;

/// Caller policy controlling how lookahead executes when `lookahead_frames > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LookaheadPolicy {
    /// Use in-memory buffering when it fits within the RAM/VRAM allowance; fall back
    /// to the byte-bounded compressed packet ring when available and within budget,
    /// then to two-pass execution on seekable offline inputs when constrained.
    #[default]
    Auto,
    /// Require single-pass in-memory decoded frame buffering; fail upfront if the
    /// requested window exceeds the retained-image allowance.
    InMemory,
    /// Require single-pass compressed packet-ring buffering (demux once, hold
    /// compressed packets in RAM, decode with independent analysis and delayed render
    /// cursors); fail upfront if unsupported or over budget.
    PacketRing,
    /// Always use two-pass execution (Pass 1 analysis, rewind, Pass 2 render) with O(1)
    /// pixel memory; fail upfront if the source is live or cannot rewind.
    TwoPass,
}

impl LookaheadPolicy {
    /// Canonical lowercase CLI/config token for this policy.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::InMemory => "in-memory",
            Self::PacketRing => "packet-ring",
            Self::TwoPass => "two-pass",
        }
    }
}

impl fmt::Display for LookaheadPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LookaheadPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "in-memory" | "in_memory" | "memory" => Ok(Self::InMemory),
            "packet-ring" | "packet_ring" | "compressed" => Ok(Self::PacketRing),
            "two-pass" | "two_pass" | "twopass" => Ok(Self::TwoPass),
            other => Err(format!(
                "invalid lookahead mode '{other}' (expected auto, in-memory, packet-ring, or two-pass)"
            )),
        }
    }
}

/// Active lookahead execution mode resolved for a session run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LookaheadMode {
    /// Lookahead disabled (`lookahead_frames == 0`).
    #[default]
    Disabled,
    /// Single-pass lookahead retaining `N + 1` decoded frame sets in RAM or VRAM.
    InMemory,
    /// Single-pass lookahead retaining compressed packets in a byte-bounded RAM ring
    /// with independent analysis and delayed render cursors.
    PacketRing,
    /// Two-pass lookahead: Pass 1 decodes for AI tracking/panning with O(1) pixel
    /// memory, rewinds the source, and Pass 2 decodes for stitching and encoding.
    TwoPass,
}

impl LookaheadMode {
    /// Canonical snake_case label for logs, telemetry, and reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::InMemory => "in_memory",
            Self::PacketRing => "packet_ring",
            Self::TwoPass => "two_pass",
        }
    }
}

impl fmt::Display for LookaheadMode {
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

/// Default host RAM cap for the compressed packet ring when no caller budget is set.
pub(crate) const DEFAULT_PACKET_RING_BYTES: usize = 256 * 1024 * 1024;
/// Minimum compressed packet-ring budget required to admit [`LookaheadMode::PacketRing`].
pub(crate) const MIN_PACKET_RING_BYTES: usize = 1024 * 1024;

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

/// Result of checking combined working-set headroom for dual-cursor compressed packet-ring mode.
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PacketRingHeadroom {
    /// Dual decoders + immediate staging fit; on UMA, `uma_ring_cap` bounds the
    /// remaining safe host RAM available for compressed packets (`None` on discrete GPUs).
    Fit { uma_ring_cap: Option<usize> },
    /// Exceeded GPU headroom (`W > G`).
    ExceedsGpu { required: u64, gpu_headroom: u64 },
    /// Exceeded unified-memory host headroom (`W >= H`).
    ExceedsHost { required: u64, host_headroom: u64 },
    /// Unified-memory adapter could not read host RAM.
    MissingHostMemory,
}

/// Evaluate dual-cursor packet-ring GPU and (on UMA) shared-host working-set admission
/// separately from decoded-pool retention fractions.
#[cfg(feature = "gpu")]
pub(crate) fn packet_ring_working_set_headroom(
    info: reco_interop::gpu::DeviceMemoryInfo,
    dual_decoder_reserve: usize,
    staging_bytes: usize,
) -> PacketRingHeadroom {
    let required = (dual_decoder_reserve as u64).saturating_add(staging_bytes as u64);
    let gpu_headroom = gpu_headroom_bytes(info.gpu_free_bytes, info.gpu_budget_bytes);
    if required > gpu_headroom {
        return PacketRingHeadroom::ExceedsGpu {
            required,
            gpu_headroom,
        };
    }
    let Some(kind) = info.unified_memory else {
        return PacketRingHeadroom::Fit { uma_ring_cap: None };
    };
    let Some(host) = info.host else {
        return PacketRingHeadroom::MissingHostMemory;
    };
    let host_headroom = uma_host_headroom_bytes(kind, host);
    if required >= host_headroom {
        return PacketRingHeadroom::ExceedsHost {
            required,
            host_headroom,
        };
    }
    let remaining = usize::try_from(host_headroom.saturating_sub(required)).unwrap_or(usize::MAX);
    PacketRingHeadroom::Fit {
        uma_ring_cap: Some(remaining),
    }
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

            // Windows 8 GB Surface iGPU (DXGI LOCAL budget ~4.07 GB, physical RAM 8 GB,
            // 3.47 GB free GPU, 3.20 GB avail RAM, 5.23 GB commit avail, 769 MB 4K reserve):
            // physical pool ceiling is 2.0 GB (25% of 8 GB), NOT 25% of DXGI's 4.07 GB.
            let surface = DeviceMemoryInfo {
                gpu_free_bytes: 3_470_000_000,
                gpu_budget_bytes: 4_069_000_000,
                unified_memory: Some(UnifiedMemoryKind::Standard),
                host: Some(HostMemory {
                    available_bytes: 3_200 * 1024 * 1024,
                    total_bytes: 8_002_000_000,
                    commit_available_bytes: Some(5_235 * 1024 * 1024),
                }),
            };
            let d4k = 769_000_000usize;
            let surface_pool = lookahead_pool_allowance_bytes(surface, d4k).unwrap();
            // Admits 0.5s (0.40 GB) and 1.0s (0.77 GB), rejects 3s (2.26 GB) and 4s (3.01 GB).
            assert!((1_300_000_000..2_264_000_000).contains(&surface_pool));
            // Packet-ring (2*D + 50 MB staging = 1.59 GB) fits GPU (2.85 GB) and host (2.20 GB).
            match packet_ring_working_set_headroom(surface, d4k * 2, 50_000_000) {
                PacketRingHeadroom::Fit {
                    uma_ring_cap: Some(cap),
                } => assert!(cap >= 500_000_000),
                other => panic!("expected Surface packet-ring Fit, got {other:?}"),
            }
            // Tight commit headroom clamps Windows UMA cleanly.
            let tight_commit = DeviceMemoryInfo {
                host: Some(HostMemory {
                    available_bytes: 4 * GIB,
                    total_bytes: 16 * GIB,
                    commit_available_bytes: Some(700 * 1024 * 1024),
                }),
                ..surface
            };
            assert_eq!(
                lookahead_pool_allowance_bytes(tight_commit, 0).unwrap(),
                (700 - 512) * 1024 * 1024
            );
            // Missing host reading on UMA fails closed (returns None / MissingHostMemory).
            let missing_host = DeviceMemoryInfo {
                host: None,
                ..surface
            };
            assert!(lookahead_pool_allowance_bytes(missing_host, 0).is_none());
            assert_eq!(
                packet_ring_working_set_headroom(missing_host, d4k * 2, 0),
                PacketRingHeadroom::MissingHostMemory
            );
            // Zero decoder reserve (W == 0, e.g. software source on UMA) must STILL
            // enforce UMA host headroom and fail closed on missing host readings.
            assert_eq!(
                packet_ring_working_set_headroom(missing_host, 0, 0),
                PacketRingHeadroom::MissingHostMemory
            );
            let tight_uma_cgroup = DeviceMemoryInfo {
                host: Some(HostMemory {
                    available_bytes: 900 * 1024 * 1024,
                    total_bytes: 900 * 1024 * 1024,
                    commit_available_bytes: None,
                }),
                ..surface
            };
            assert_eq!(
                packet_ring_working_set_headroom(tight_uma_cgroup, 0, 0),
                PacketRingHeadroom::ExceedsHost {
                    required: 0,
                    host_headroom: 0,
                }
            );

            // Apple Silicon unified memory preserves 2 GiB host reserve and Metal headroom.
            let apple = |gpu_free, gpu_budget, avail, total| DeviceMemoryInfo {
                gpu_free_bytes: gpu_free,
                gpu_budget_bytes: gpu_budget,
                unified_memory: Some(UnifiedMemoryKind::Apple),
                host: Some(HostMemory {
                    available_bytes: avail,
                    total_bytes: total,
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
            assert_eq!(
                (
                    lookahead_pool_allowance_bytes(
                        apple(17 * GIB, 18 * GIB, 14 * GIB, 24 * GIB),
                        0
                    )
                    .unwrap(),
                    lookahead_pool_allowance_bytes(
                        apple(23 * GIB, 24 * GIB, 20 * GIB, 32 * GIB),
                        0
                    )
                    .unwrap(),
                    lookahead_pool_allowance_bytes(
                        apple(47 * GIB, 48 * GIB, 44 * GIB, 64 * GIB),
                        0
                    )
                    .unwrap(),
                    lookahead_pool_allowance_bytes(apple(2 * GIB, 24 * GIB, 20 * GIB, 32 * GIB), 0)
                        .unwrap(),
                ),
                (
                    (6 * GIB) as usize,
                    (8 * GIB) as usize,
                    (16 * GIB) as usize,
                    (2 * GIB - DISCRETE_FREE_RESERVE_BYTES) as usize
                )
            );

            // Discrete GPU headroom: min(70% total, free - 512 MiB) - D.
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
            assert_eq!(
                packet_ring_working_set_headroom(
                    discrete(10 * GIB, 12 * GIB),
                    (2 * GIB) as usize,
                    0
                ),
                PacketRingHeadroom::Fit { uma_ring_cap: None }
            );
        }

        // Policy parsing/display and resolved mode labels.
        for (raw, policy) in [
            ("auto", LookaheadPolicy::Auto),
            ("in-memory", LookaheadPolicy::InMemory),
            ("in_memory", LookaheadPolicy::InMemory),
            ("memory", LookaheadPolicy::InMemory),
            ("packet-ring", LookaheadPolicy::PacketRing),
            ("packet_ring", LookaheadPolicy::PacketRing),
            ("compressed", LookaheadPolicy::PacketRing),
            ("two-pass", LookaheadPolicy::TwoPass),
            ("two_pass", LookaheadPolicy::TwoPass),
            ("twopass", LookaheadPolicy::TwoPass),
        ] {
            assert_eq!(raw.parse::<LookaheadPolicy>().unwrap(), policy);
        }
        assert!("bogus".parse::<LookaheadPolicy>().is_err());
        assert_eq!(LookaheadPolicy::Auto.to_string(), "auto");
        assert_eq!(LookaheadPolicy::InMemory.to_string(), "in-memory");
        assert_eq!(LookaheadPolicy::PacketRing.to_string(), "packet-ring");
        assert_eq!(LookaheadPolicy::TwoPass.to_string(), "two-pass");
        assert_eq!(LookaheadMode::Disabled.to_string(), "disabled");
        assert_eq!(LookaheadMode::InMemory.to_string(), "in_memory");
        assert_eq!(LookaheadMode::PacketRing.to_string(), "packet_ring");
        assert_eq!(LookaheadMode::TwoPass.to_string(), "two_pass");
    }
}
