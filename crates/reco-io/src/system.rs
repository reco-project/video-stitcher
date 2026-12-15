//! OS runtime reliability helpers for long-running video processing.
//!
//! Provides two process-level hardening primitives:
//! - [`raise_open_file_limit`]: raises the Unix `RLIMIT_NOFILE` soft limit at
//!   startup so multi-camera spanned inputs, FFmpeg worker threads, and GPU
//!   interchange handles do not exhaust low OS defaults (such as macOS's 256).
//! - [`SleepInhibitor`]: best-effort RAII guard that prevents OS idle sleep
//!   during long exports and calibrations, releasing automatically on drop or
//!   process termination.

const DEFAULT_INHIBIT_REASON: &str = "Video export in progress";

/// Sanitize a human-readable sleep inhibition reason to printable non-empty
/// ASCII so it is safe for both `systemd-inhibit --why=` and Windows UTF-16
/// power request strings.
fn sanitize_reason(reason: &str) -> String {
    let cleaned: String = reason
        .chars()
        .filter(|c| c.is_ascii() && !c.is_ascii_control())
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        DEFAULT_INHIBIT_REASON.to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Raise the process open-file-descriptor soft limit (`RLIMIT_NOFILE`) to at
/// least `min_soft`, clamped to the current hard limit `rlim_max`.
///
/// Never lowers an already-higher soft limit and never panics or aborts
/// startup. Returns `Some(effective_soft_limit)` on Unix when the soft limit is
/// already sufficient or raised successfully, or `None` on non-Unix platforms
/// or if the OS rejects the call.
#[cfg(unix)]
pub fn raise_open_file_limit(min_soft: u64) -> Option<u64> {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `rl` is a valid, initialized `libc::rlimit` struct for the kernel
    // to populate with the current `RLIMIT_NOFILE` soft and hard limits.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut rl) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        log::debug!("getrlimit(RLIMIT_NOFILE) failed: {err}");
        return None;
    }

    #[allow(clippy::unnecessary_cast)]
    let cur = rl.rlim_cur as u64;
    #[allow(clippy::unnecessary_cast)]
    let max = rl.rlim_max as u64;

    if rl.rlim_cur == libc::RLIM_INFINITY || cur >= min_soft {
        log::debug!("RLIMIT_NOFILE soft limit already {cur} (requested >= {min_soft}, hard={max})");
        return Some(cur);
    }

    let desired = min_soft.min(max);
    if desired <= cur {
        log::debug!(
            "RLIMIT_NOFILE soft limit {cur} already at hard limit {max} (requested {min_soft})"
        );
        return Some(cur);
    }

    let try_set = |target: u64, rlim_max: libc::rlim_t| -> Result<u64, std::io::Error> {
        // `target` is clamped to `rl.rlim_max`, so it always fits in `libc::rlim_t`.
        #[allow(clippy::unnecessary_cast)]
        let rlim_cur = target as libc::rlim_t;
        let next = libc::rlimit { rlim_cur, rlim_max };
        // SAFETY: `next` is a valid `libc::rlimit` passed by const pointer.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &next) } == 0 {
            Ok(target)
        } else {
            Err(std::io::Error::last_os_error())
        }
    };

    match try_set(desired, rl.rlim_max) {
        Ok(new_soft) => {
            log::debug!("Raised RLIMIT_NOFILE soft limit from {cur} to {new_soft} (hard={max})");
            Some(new_soft)
        }
        Err(err) => {
            #[cfg(target_os = "macos")]
            if err.raw_os_error() == Some(libc::EINVAL) {
                // macOS reports `RLIM_INFINITY` for `rlim_max` by default while
                // rejecting `setrlimit` values above `OPEN_MAX` (10240 in
                // `<sys/syslimits.h>`) or `kern.maxfilesperproc` with `EINVAL`.
                const MACOS_OPEN_MAX: u64 = 10_240;
                const MACOS_FALLBACK_MIN: u64 = 4_096;

                let mut prev = desired;
                for cap in [MACOS_OPEN_MAX, MACOS_FALLBACK_MIN] {
                    let fallback = desired.min(cap);
                    if fallback >= prev || fallback <= cur {
                        continue;
                    }
                    prev = fallback;
                    match try_set(fallback, rl.rlim_max) {
                        Ok(new_soft) => {
                            log::debug!(
                                "Raised RLIMIT_NOFILE soft limit from {cur} to {new_soft} \
                                 (macOS fallback after EINVAL for {desired}, hard={max})"
                            );
                            return Some(new_soft);
                        }
                        Err(fallback_err) if fallback_err.raw_os_error() == Some(libc::EINVAL) => {
                            continue;
                        }
                        Err(fallback_err) => {
                            log::debug!(
                                "setrlimit(RLIMIT_NOFILE, {fallback}) failed on macOS fallback: {fallback_err}"
                            );
                            return None;
                        }
                    }
                }
            }

            log::debug!(
                "setrlimit(RLIMIT_NOFILE, {desired}) failed (cur={cur}, hard={max}): {err}"
            );
            None
        }
    }
}

/// Raise the process open-file-descriptor soft limit (`RLIMIT_NOFILE`) on Unix.
///
/// Always returns `None` on non-Unix platforms.
#[cfg(not(unix))]
pub fn raise_open_file_limit(_min_soft: u64) -> Option<u64> {
    None
}

/// Best-effort RAII guard that prevents OS idle sleep while alive.
///
/// Releases immediately on [`Drop`] and automatically if the process terminates
/// unexpectedly. Failure to acquire inhibition (for example in containers,
/// headless CI, or unsupported platforms) is logged at `debug` level and
/// results in a no-op guard.
pub struct SleepInhibitor {
    guard: Option<platform::Guard>,
}

impl SleepInhibitor {
    /// Acquire an OS sleep inhibition guard for the given human-readable reason.
    ///
    /// Never fails or panics; when OS sleep inhibition is unavailable, returns
    /// an inactive no-op guard.
    #[must_use = "dropping SleepInhibitor immediately releases sleep inhibition"]
    pub fn acquire(reason: &str) -> Self {
        let sanitized = sanitize_reason(reason);
        Self {
            guard: platform::Guard::acquire(&sanitized),
        }
    }
}

impl std::fmt::Debug for SleepInhibitor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SleepInhibitor")
            .field("active", &self.guard.is_some())
            .finish()
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::Power::{
        PowerClearRequest, PowerCreateRequest, PowerRequestSystemRequired, PowerSetRequest,
    };
    use windows::Win32::System::SystemServices::POWER_REQUEST_CONTEXT_VERSION;
    use windows::Win32::System::Threading::{
        POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT, REASON_CONTEXT_0,
    };
    use windows::core::PWSTR;

    pub(super) struct Guard {
        handle: HANDLE,
    }

    // SAFETY: Kernel power request handles created by `PowerCreateRequest` are
    // process-global kernel objects, not thread-affine. `Guard` holds unique
    // ownership and clears/closes the handle in `Drop`.
    unsafe impl Send for Guard {}

    impl Guard {
        pub(super) fn acquire(reason: &str) -> Option<Self> {
            let mut wide: Vec<u16> = reason.encode_utf16().chain(std::iter::once(0)).collect();
            let context = REASON_CONTEXT {
                Version: POWER_REQUEST_CONTEXT_VERSION,
                Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
                Reason: REASON_CONTEXT_0 {
                    SimpleReasonString: PWSTR::from_raw(wide.as_mut_ptr()),
                },
            };

            // SAFETY: `context` points to a valid `REASON_CONTEXT` whose
            // `SimpleReasonString` points to the null-terminated UTF-16 buffer
            // `wide`, which stays alive for the duration of the call.
            let handle = match unsafe { PowerCreateRequest(&context) } {
                Ok(handle) => handle,
                Err(err) => {
                    log::debug!("PowerCreateRequest failed: {err}");
                    return None;
                }
            };

            // SAFETY: `handle` is a valid kernel power request handle returned
            // by `PowerCreateRequest` and uniquely owned here.
            if let Err(err) = unsafe { PowerSetRequest(handle, PowerRequestSystemRequired) } {
                log::debug!("PowerSetRequest(PowerRequestSystemRequired) failed: {err}");
                // SAFETY: `handle` is still live and must be closed on failure.
                let _ = unsafe { CloseHandle(handle) };
                return None;
            }

            log::debug!("Acquired Windows power request (PowerRequestSystemRequired)");
            Some(Self { handle })
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if !self.handle.is_invalid() {
                // SAFETY: `self.handle` is a live power request handle owned
                // exclusively by `self` with `PowerRequestSystemRequired` set.
                unsafe {
                    let _ = PowerClearRequest(self.handle, PowerRequestSystemRequired);
                    let _ = CloseHandle(self.handle);
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::process::{Child, Command, Stdio};

    pub(super) struct Guard {
        child: Child,
    }

    impl Guard {
        pub(super) fn acquire(_reason: &str) -> Option<Self> {
            let pid = std::process::id().to_string();
            match Command::new("/usr/bin/caffeinate")
                .args(["-i", "-w", &pid])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                Ok(child) => {
                    log::debug!("Acquired macOS sleep inhibitor via /usr/bin/caffeinate");
                    Some(Self { child })
                }
                Err(err) => {
                    log::debug!("Sleep inhibition unavailable (/usr/bin/caffeinate): {err}");
                    None
                }
            }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use std::io::{Read, Write};
    use std::os::fd::AsRawFd;
    use std::process::{Child, ChildStdin, Command, Stdio};
    use std::time::{Duration, Instant};

    const ACQUIRE_WAIT_TIMEOUT: Duration = Duration::from_millis(250);
    const DROP_WAIT_TIMEOUT: Duration = Duration::from_millis(200);
    const DROP_POLL_INTERVAL: Duration = Duration::from_millis(5);
    const HANDSHAKE_BYTE: u8 = b'r';

    pub(super) struct Guard {
        stdin: Option<ChildStdin>,
        pub(super) child: Child,
    }

    impl Guard {
        pub(super) fn acquire(reason: &str) -> Option<Self> {
            let mut cmd = Command::new("systemd-inhibit");
            cmd.args([
                "--what=idle:sleep",
                "--who=Reco",
                &format!("--why={reason}"),
                "--mode=block",
                "cat",
            ]);
            Self::spawn_and_verify(cmd)
        }

        /// Spawn an inhibitor wrapper running `cat` and confirm via a 1-byte
        /// stdin->stdout echo handshake that the inhibitor acquired its lock
        /// and exec'd `cat`. Reaps the child immediately on failure so no
        /// zombie lingers if lock acquisition fails.
        pub(super) fn spawn_and_verify(mut cmd: Command) -> Option<Self> {
            let mut child = match cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
            {
                Ok(child) => child,
                Err(err) => {
                    log::debug!("Sleep inhibition unavailable (systemd-inhibit): {err}");
                    return None;
                }
            };

            let (Some(mut stdin), Some(mut stdout)) = (child.stdin.take(), child.stdout.take())
            else {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            };

            if stdin.write_all(&[HANDSHAKE_BYTE]).is_err() || stdin.flush().is_err() {
                drop(stdin);
                let _ = child.kill();
                let _ = child.wait();
                log::debug!("Sleep inhibition unavailable: failed to write readiness probe");
                return None;
            }

            if !wait_for_ready_byte(&mut stdout, ACQUIRE_WAIT_TIMEOUT) {
                drop(stdin);
                drop(stdout);
                let _ = child.kill();
                let _ = child.wait();
                log::debug!("Sleep inhibition unavailable: systemd-inhibit failed to acquire lock");
                return None;
            }

            // No further writes will be sent to `stdin`, so `cat` stays blocked
            // on `read(stdin)` until `Drop` closes `stdin`.
            drop(stdout);

            log::debug!("Acquired Linux sleep inhibitor via systemd-inhibit");
            Some(Self {
                stdin: Some(stdin),
                child,
            })
        }
    }

    fn wait_for_ready_byte(stdout: &mut std::process::ChildStdout, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let fd = stdout.as_raw_fd();
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let timeout_ms = i32::try_from(remaining.as_millis()).unwrap_or(i32::MAX);
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: `pfd` is a valid single-element `pollfd` array for an open pipe fd.
            let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
            if rc < 0 {
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return false;
            }
            if rc == 0 {
                return false;
            }
            if (pfd.revents & libc::POLLIN) != 0 {
                let mut byte = [0u8; 1];
                return matches!(stdout.read(&mut byte), Ok(1) if byte[0] == HANDSHAKE_BYTE);
            }
            // POLLHUP / POLLERR / POLLNVAL without data: child exited before exec'ing `cat`.
            return false;
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            // Close stdin first so `cat` sees EOF and exits cleanly.
            drop(self.stdin.take());

            let deadline = Instant::now() + DROP_WAIT_TIMEOUT;
            loop {
                match self.child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) if Instant::now() >= deadline => break,
                    Ok(None) => std::thread::sleep(DROP_POLL_INTERVAL),
                    Err(_) => break,
                }
            }

            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
mod platform {
    pub(super) struct Guard;

    impl Guard {
        pub(super) fn acquire(_reason: &str) -> Option<Self> {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_inhibitor_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<SleepInhibitor>();
    }

    #[test]
    fn sanitize_reason_handles_empty_and_control_chars() {
        assert_eq!(sanitize_reason("Reco CLI export"), "Reco CLI export");
        assert_eq!(sanitize_reason(""), DEFAULT_INHIBIT_REASON);
        assert_eq!(sanitize_reason(" \t\r\n\0\x1b "), DEFAULT_INHIBIT_REASON);
        assert_eq!(sanitize_reason("  Reco\0\nexport\x7f  "), "Recoexport");
    }

    #[test]
    fn sleep_inhibitor_acquire_and_immediate_drop_is_clean() {
        for reason in ["Reco unit test", "", "\0\n\r\t\x1b"] {
            let guard = SleepInhibitor::acquire(reason);
            let _debug = format!("{guard:?}");

            #[cfg(target_os = "linux")]
            let child_pid = guard.guard.as_ref().map(|g| g.child.id());

            drop(guard);

            #[cfg(target_os = "linux")]
            if let Some(pid) = child_pid {
                // SAFETY: Non-blocking `waitpid` on a child PID we spawned and
                // reaped in `Drop`; a return of `-1` (`ECHILD`) confirms no
                // zombie remains.
                let status = unsafe {
                    libc::waitpid(pid as libc::pid_t, std::ptr::null_mut(), libc::WNOHANG)
                };
                assert_eq!(
                    status, -1,
                    "expected systemd-inhibit child {pid} to be reaped on Drop"
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_inhibitor_handshake_verifies_liveness_and_reaps_failures() {
        // Immediate-exit command simulates `systemd-inhibit` failing to acquire a lock.
        let failed = platform::Guard::spawn_and_verify(std::process::Command::new("false"));
        assert!(failed.is_none());

        // `cat` echoes the readiness byte and stays live until Drop closes stdin.
        let active = platform::Guard::spawn_and_verify(std::process::Command::new("cat"))
            .expect("cat readiness handshake should succeed");
        let pid = active.child.id();
        drop(active);

        // SAFETY: Non-blocking `waitpid` confirms the reaped `cat` child left no zombie.
        let status =
            unsafe { libc::waitpid(pid as libc::pid_t, std::ptr::null_mut(), libc::WNOHANG) };
        assert_eq!(status, -1, "expected child {pid} to be reaped on Drop");
    }

    #[cfg(unix)]
    #[test]
    fn raise_open_file_limit_respects_bounds() {
        let mut before = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `before` is a valid initialized `libc::rlimit`.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut before) },
            0
        );
        #[allow(clippy::unnecessary_cast)]
        let before_cur = before.rlim_cur as u64;
        #[allow(clippy::unnecessary_cast)]
        let before_max = before.rlim_max as u64;

        let keep = raise_open_file_limit(0).expect("RLIMIT_NOFILE query should succeed");
        assert!(keep > 0);
        assert_eq!(
            keep, before_cur,
            "raise_open_file_limit(0) must not lower an existing soft limit"
        );

        let raised = raise_open_file_limit(4096).expect("RLIMIT_NOFILE raise should succeed");
        assert!(
            raised >= 4096u64.min(before_max),
            "raised limit {raised} should be >= min(4096, {before_max})"
        );
        assert!(
            raised <= before_max,
            "raised limit {raised} must not exceed hard limit {before_max}"
        );
        assert!(
            raised >= before_cur,
            "raised limit {raised} must not be lower than previous soft limit {before_cur}"
        );

        let mut after = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `after` is a valid initialized `libc::rlimit`.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut after) },
            0
        );
        #[allow(clippy::unnecessary_cast)]
        let after_cur = after.rlim_cur as u64;
        assert_eq!(after_cur, raised);
    }
}
