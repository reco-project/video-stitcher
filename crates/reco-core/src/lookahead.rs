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

#[cfg(any(feature = "gpu", test))]
pub(crate) const DISCRETE_BUDGET_FRACTION: f64 = 0.70;
#[cfg(any(feature = "gpu", test))]
pub(crate) const DISCRETE_FREE_RESERVE_BYTES: u64 = 512 * 1024 * 1024;
#[cfg(any(feature = "gpu", test))]
pub(crate) const UNIFIED_TOTAL_BUDGET_FRACTION: f64 = 0.25;
#[cfg(any(feature = "gpu", test))]
pub(crate) const UNIFIED_AVAILABLE_BUDGET_FRACTION: f64 = 0.50;
#[cfg(any(feature = "gpu", test))]
pub(crate) const UNIFIED_HOST_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Default host RAM cap for the compressed packet ring when no caller budget is set.
pub(crate) const DEFAULT_PACKET_RING_BYTES: usize = 256 * 1024 * 1024;
/// Minimum compressed packet-ring budget required to admit [`LookaheadMode::PacketRing`].
pub(crate) const MIN_PACKET_RING_BYTES: usize = 1024 * 1024;

#[cfg(any(feature = "gpu", test))]
pub(crate) fn discrete_vram_budget_bytes(free_vram: u64, total_vram: u64) -> usize {
    let total_based = (total_vram as f64 * DISCRETE_BUDGET_FRACTION) as u64;
    let budget = free_vram
        .saturating_sub(DISCRETE_FREE_RESERVE_BYTES)
        .min(total_based);
    usize::try_from(budget).unwrap_or(usize::MAX)
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn unified_gpu_budget_bytes(free_bytes: u64, total_bytes: u64) -> usize {
    let budget = ((total_bytes as f64 * UNIFIED_TOTAL_BUDGET_FRACTION) as u64)
        .min((free_bytes as f64 * UNIFIED_AVAILABLE_BUDGET_FRACTION) as u64)
        .min(free_bytes.saturating_sub(DISCRETE_FREE_RESERVE_BYTES));
    usize::try_from(budget).unwrap_or(usize::MAX)
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn unified_memory_budget_bytes(
    gpu_free: u64,
    gpu_total: u64,
    host_available: u64,
    host_total: u64,
) -> usize {
    let gpu_headroom = gpu_free
        .saturating_sub(DISCRETE_FREE_RESERVE_BYTES)
        .min((gpu_total as f64 * DISCRETE_BUDGET_FRACTION) as u64);
    let host_budget = ((host_total as f64 * UNIFIED_TOTAL_BUDGET_FRACTION) as u64)
        .min((host_available as f64 * UNIFIED_AVAILABLE_BUDGET_FRACTION) as u64)
        .min(host_available.saturating_sub(UNIFIED_HOST_RESERVE_BYTES));
    usize::try_from(gpu_headroom.min(host_budget)).unwrap_or(usize::MAX)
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
        assert_eq!(
            unified_gpu_budget_bytes(8 * GIB, 16 * GIB),
            4 * GIB as usize
        );
        assert_eq!(unified_gpu_budget_bytes(2 * GIB, 16 * GIB), GIB as usize);
        assert_eq!(unified_gpu_budget_bytes(256 * 1024 * 1024, 16 * GIB), 0);

        let per_8k = image_bytes(&[(7680, 4320); 2], 2).unwrap();
        let typ16 = unified_memory_budget_bytes(12_500_000_000, 12_700_000_000, 6 * GIB, 16 * GIB);
        let idle16 =
            unified_memory_budget_bytes(12_500_000_000, 12_700_000_000, 10 * GIB, 16 * GIB);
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
            unified_memory_budget_bytes(12_500_000_000, 12_700_000_000, 2 * GIB, 16 * GIB),
            0
        );
        assert_eq!(
            (
                unified_memory_budget_bytes(17 * GIB, 18 * GIB, 14 * GIB, 24 * GIB),
                unified_memory_budget_bytes(23 * GIB, 24 * GIB, 20 * GIB, 32 * GIB),
                unified_memory_budget_bytes(47 * GIB, 48 * GIB, 44 * GIB, 64 * GIB),
                unified_memory_budget_bytes(2 * GIB, 24 * GIB, 20 * GIB, 32 * GIB),
            ),
            (
                (6 * GIB) as usize,
                (8 * GIB) as usize,
                (16 * GIB) as usize,
                (2 * GIB - DISCRETE_FREE_RESERVE_BYTES) as usize
            )
        );
        let disc16 = discrete_vram_budget_bytes(14 * GIB, 16 * GIB);
        assert!(disc16 == (16.0 * GIB as f64 * 0.70) as usize && disc16 > idle16 * 2);
        // Low free VRAM must clamp to actual available headroom rather than jumping back
        // to the total-VRAM cap (which triggers PCIe thrashing when another app holds VRAM).
        assert_eq!(discrete_vram_budget_bytes(0, 5_520_000_000), 0);
        assert_eq!(
            discrete_vram_budget_bytes(DISCRETE_FREE_RESERVE_BYTES, 12 * GIB),
            0
        );
        assert_eq!(
            discrete_vram_budget_bytes(DISCRETE_FREE_RESERVE_BYTES - 1, 12 * GIB),
            0
        );
        // Strictly below total/8 (1.5 GiB on 12 GiB): must stay bounded by free - 512 MiB.
        assert_eq!(
            discrete_vram_budget_bytes(GIB, 12 * GIB),
            (GIB - DISCRETE_FREE_RESERVE_BYTES) as usize
        );
        // Monotonic across the total/8 boundary (no upward jump when free drops below 1/8).
        let eighth = 12 * GIB / 8;
        let below_eighth = discrete_vram_budget_bytes(eighth - 1, 12 * GIB);
        let at_eighth = discrete_vram_budget_bytes(eighth, 12 * GIB);
        assert!(below_eighth <= at_eighth);
        assert_eq!(
            below_eighth,
            (eighth - 1 - DISCRETE_FREE_RESERVE_BYTES) as usize
        );
        // Zero total caps to zero; free > total still caps at 70% of total.
        assert_eq!(discrete_vram_budget_bytes(4 * GIB, 0), 0);
        assert_eq!(
            discrete_vram_budget_bytes(20 * GIB, 12 * GIB),
            (12.0 * GIB as f64 * DISCRETE_BUDGET_FRACTION) as usize
        );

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
