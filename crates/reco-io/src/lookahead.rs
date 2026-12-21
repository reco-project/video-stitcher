//! Admission policy for lookahead image storage and compressed packet rings,
//! sampled once per job.

/// Query `(available, total, commit_available)` host RAM bytes on the current OS,
/// clamping against visible Linux cgroup v2/v1 hierarchies and macOS active-memory
/// bounds.
fn host_ram_bounds() -> Result<(u64, u64, Option<u64>), String> {
    #[cfg(target_os = "windows")]
    {
        use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        // SAFETY: `status.dwLength` is initialized to `size_of::<MEMORYSTATUSEX>()`.
        unsafe { GlobalMemoryStatusEx(&mut status) }
            .map_err(|err| format!("cannot query Windows memory status: {err}"))?;
        if status.ullTotalPhys == 0 {
            return Err("Windows memory query reported zero physical RAM".into());
        }
        return Ok((
            status.ullAvailPhys,
            status.ullTotalPhys,
            Some(status.ullAvailPageFile),
        ));
    }
    #[cfg(not(target_os = "windows"))]
    {
        let mut system = sysinfo::System::new();
        system.refresh_memory_specifics(sysinfo::MemoryRefreshKind::nothing().with_ram());
        let available = system.available_memory();
        let total = system.total_memory();
        #[cfg(target_os = "macos")]
        let (available, total) = (
            macos_available_memory(available, total, system.used_memory()),
            total,
        );
        #[cfg(target_os = "linux")]
        let (available, total) = reco_interop::cgroup::available_and_limit(available, total)
            .map_err(|error| {
                format!(
                    "cannot resolve lookahead cgroup memory allowance: {error}; provide an explicit byte budget"
                )
            })?;
        Ok((available, total, None))
    }
}

/// Choose an image allowance, preserving an explicit caller override.
///
/// Host storage (including GPU upload paths) uses half the currently available
/// RAM, limited by the process's visible Linux cgroup ancestors. Unresolved
/// Linux hierarchies require an explicit allowance. This leaves room for
/// decoders, output and inference but is not a process-memory guarantee.
/// On macOS, available RAM is capped at total minus used memory to exclude
/// active application memory that the OS could reclaim through compression.
/// Unknown availability is an error, never an unlimited fallback. Explicit
/// allowances do not bypass the session's native driver admission check.
pub fn image_budget(explicit_bytes: Option<usize>) -> Result<usize, String> {
    if let Some(bytes) = explicit_bytes {
        return nonzero(bytes);
    }
    let (available, _, _) = host_ram_bounds()?;
    let bytes = usize::try_from(available / 2).unwrap_or(usize::MAX);
    nonzero(bytes)
}

#[cfg(any(target_os = "macos", test))]
fn macos_available_memory(available: u64, total: u64, used: u64) -> u64 {
    // Apple's pressure metric includes active anonymous pages; sysinfo's used
    // count includes active anonymous, wired, and compressed storage while
    // excluding reclaimable caches.
    available.min(total.saturating_sub(used))
}

/// Choose a native image allowance from GPU memory (clamped by host RAM and
/// commit headroom on unified-memory systems, minus `decoder_reserve_bytes` for
/// concurrent decoder surfaces), falling back to host policy only when the GPU
/// backend exposes no memory API (e.g. CPU adapters). A failed unified-memory
/// host-RAM query returns an error rather than bypassing the combined guard.
/// An explicit override still applies and does not bypass native admission checks.
#[cfg(feature = "gpu")]
pub fn native_image_budget(
    gpu: &reco_core::gpu::GpuContext,
    explicit_bytes: Option<usize>,
    decoder_reserve_bytes: usize,
) -> Result<usize, String> {
    if let Some(bytes) = explicit_bytes {
        return nonzero(bytes);
    }
    match reco_core::gpu::lookahead_memory_budget(gpu)? {
        Some(budget) => {
            let usable = budget.pool_allowance(0, decoder_reserve_bytes);
            if usable == 0 {
                let kind = if budget.unified_memory {
                    "unified memory"
                } else {
                    "VRAM"
                };
                if !budget.unified_memory {
                    log::warn!(
                        "Low free VRAM ({:.2}/{:.2} GB free, {:.2} GB decoder reserve); no lookahead VRAM budget available",
                        budget.reported_free_bytes as f64 / 1e9,
                        budget.total_bytes as f64 / 1e9,
                        decoder_reserve_bytes as f64 / 1e9,
                    );
                }
                return Err(format!(
                    "no lookahead {kind} allowance is available ({:.2}/{:.2} GB free, {:.2} GB decoder reserve); disable lookahead or use packet-ring/two-pass mode",
                    budget.reported_free_bytes as f64 / 1e9,
                    budget.total_bytes as f64 / 1e9,
                    decoder_reserve_bytes as f64 / 1e9,
                ));
            }
            Ok(usable)
        }
        None => image_budget(None),
    }
}

/// Proportional host RAM cap for automatic compressed packet-ring sizing:
/// `min(25% total, 50% available, commit_available - 512 MiB)` (cgroup-clamped
/// on Linux). Unified-memory GPU sessions additionally clamp this against
/// remaining shared host headroom after reserving dual-cursor decoder working sets.
fn proportional_packet_ring_bytes(
    available: u64,
    total: u64,
    commit_available: Option<u64>,
) -> usize {
    const COMMIT_RESERVE_BYTES: u64 = 512 * 1024 * 1024;
    let total_cap = (total as f64 * 0.25) as u64;
    let avail_cap = available / 2;
    let commit_cap = commit_available.map_or(u64::MAX, |c| c.saturating_sub(COMMIT_RESERVE_BYTES));
    usize::try_from(total_cap.min(avail_cap).min(commit_cap)).unwrap_or(usize::MAX)
}

/// Choose a host RAM cap for compressed packet-ring lookahead, preserving an
/// explicit caller override and otherwise sizing proportionally to host RAM
/// (and OS commit/cgroup limits) without a fixed byte ceiling.
pub fn packet_ring_budget(explicit_bytes: Option<usize>) -> Result<usize, String> {
    if let Some(bytes) = explicit_bytes {
        return nonzero(bytes);
    }
    let (available, total, commit_available) = host_ram_bounds()?;
    nonzero(proportional_packet_ring_bytes(
        available,
        total,
        commit_available,
    ))
}

fn nonzero(bytes: usize) -> Result<usize, String> {
    if bytes == 0 {
        Err("no lookahead image-memory allowance is available; provide an explicit nonzero byte budget or disable lookahead".into())
    } else {
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_budget_proportional_ring_and_macos_cap() {
        assert_eq!(image_budget(Some(123)).unwrap(), 123);
        assert!(image_budget(Some(0)).is_err());
        assert!(image_budget(None).unwrap() > 0);
        assert!(packet_ring_budget(None).unwrap() > 0);
        const GIB: u64 = 1024 * 1024 * 1024;
        // 64 GiB workstation is not artificially capped at 512 MiB.
        assert_eq!(
            proportional_packet_ring_bytes(48 * GIB, 64 * GIB, None),
            (16 * GIB) as usize
        );
        // Tight Windows commit headroom clamps the ring cap cleanly.
        assert_eq!(
            proportional_packet_ring_bytes(8 * GIB, 16 * GIB, Some(GIB)),
            (512 * 1024 * 1024) as usize
        );
        // Low available RAM clamps via 50% available.
        assert_eq!(
            proportional_packet_ring_bytes(2 * GIB, 32 * GIB, None),
            GIB as usize
        );
        for (avail, total, used, expected) in [
            (8_000, 16_000, 14_000, 2_000),
            (1_000, 16_000, 14_000, 1_000),
            (0, 16_000, 14_000, 0),
            (8_000, 16_000, 16_000, 0),
            (8_000, 16_000, 17_000, 0),
            (8_000, 0, 0, 0),
            (u64::MAX, u64::MAX, 1, u64::MAX - 1),
        ] {
            assert_eq!(macos_available_memory(avail, total, used), expected);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a running systemd user manager with memory delegation"]
    fn live_systemd_memory_limit() {
        const LIMIT: usize = 256 * 1024 * 1024;
        if std::env::var_os("RECO_CGROUP_PROBE_CHILD").is_some() {
            let allowance = image_budget(None).unwrap();
            println!("256 MiB cgroup: lookahead allowance {allowance} bytes");
            assert!(allowance > 0 && allowance <= LIMIT / 2);
            return;
        }
        let status = std::process::Command::new("systemd-run")
            .args([
                "--user",
                "--pipe",
                "--wait",
                "--collect",
                "--quiet",
                "--property=MemoryMax=268435456",
                "--setenv=RECO_CGROUP_PROBE_CHILD=1",
            ])
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "lookahead::tests::live_systemd_memory_limit",
                "--ignored",
                "--nocapture",
            ])
            .status()
            .unwrap();
        assert!(status.success(), "cgroup child probe failed: {status}");
    }
}
