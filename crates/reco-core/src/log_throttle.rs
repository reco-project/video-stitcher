//! Zero-allocation power-of-two and change-based log throttling for repeating per-frame errors.

use std::fmt;

/// Stack-only 64-bit FNV-1a hasher implementing [`fmt::Write`] so formatted error messages
/// can be fingerprinted without heap allocation.
struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn finish(self) -> u64 {
        self.0
    }
}

impl fmt::Write for Fnv1a64 {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for &byte in s.as_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
        Ok(())
    }
}

/// Emission metadata returned by [`LogThrottle`] when an occurrence should be logged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThrottleEmission {
    /// 1-based count of consecutive identical occurrences including this one (`1, 2, 4, 8, ...`).
    pub occurrence: u64,
    /// Number of identical occurrences suppressed since the previous emission.
    pub suppressed: u64,
}

impl ThrottleEmission {
    /// Zero-allocation [`fmt::Display`] suffix: empty when `suppressed == 0`,
    /// otherwise `" (N suppressed)"`.
    pub const fn suffix(self) -> SuppressedSuffix {
        SuppressedSuffix(self.suppressed)
    }
}

/// Zero-allocation [`fmt::Display`] adapter returned by [`ThrottleEmission::suffix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuppressedSuffix(u64);

impl fmt::Display for SuppressedSuffix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 > 0 {
            write!(f, " ({} suppressed)", self.0)?;
        }
        Ok(())
    }
}

/// Power-of-two and message-change throttle for repeating per-frame / tick log messages.
///
/// Logs on occurrences `1, 2, 4, 8, ...` while the formatted message fingerprint stays
/// identical, resets immediately when the message changes or [`Self::reset`] is called
/// after recovery, and reports how many identical occurrences were suppressed since the
/// previous log line.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LogThrottle {
    last_hash: Option<u64>,
    occurrences: u64,
    suppressed: u64,
}

impl LogThrottle {
    /// Create an idle throttle with no active error streak.
    pub const fn new() -> Self {
        Self {
            last_hash: None,
            occurrences: 0,
            suppressed: 0,
        }
    }

    /// Record a formatted error message and return `Some` when it should be logged.
    pub fn record_args(&mut self, args: fmt::Arguments<'_>) -> Option<ThrottleEmission> {
        let mut hasher = Fnv1a64::new();
        let _ = fmt::write(&mut hasher, args);
        self.record_hash(hasher.finish())
    }

    /// Record a [`fmt::Display`] error message and return `Some` when it should be logged.
    pub fn record_display<T: fmt::Display + ?Sized>(
        &mut self,
        msg: &T,
    ) -> Option<ThrottleEmission> {
        self.record_args(format_args!("{msg}"))
    }

    /// Clear any active error streak after a successful frame or tick.
    #[inline]
    pub fn reset(&mut self) {
        if self.last_hash.is_some() {
            self.last_hash = None;
            self.occurrences = 0;
            self.suppressed = 0;
        }
    }

    fn record_hash(&mut self, hash: u64) -> Option<ThrottleEmission> {
        if self.last_hash != Some(hash) {
            self.last_hash = Some(hash);
            self.occurrences = 1;
            self.suppressed = 0;
            return Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            });
        }

        self.occurrences = self.occurrences.saturating_add(1);
        if self.occurrences.is_power_of_two() {
            let suppressed = self.suppressed;
            self.suppressed = 0;
            Some(ThrottleEmission {
                occurrence: self.occurrences,
                suppressed,
            })
        } else {
            self.suppressed = self.suppressed.saturating_add(1);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_of_two_cadence_and_suppressed_counts() {
        let mut throttle = LogThrottle::new();
        let mut emitted = Vec::new();
        for i in 1..=20 {
            if let Some(hit) = throttle.record_display("device lost") {
                emitted.push((i, hit.occurrence, hit.suppressed, hit.suffix().to_string()));
            }
        }
        assert_eq!(
            emitted,
            vec![
                (1, 1, 0, String::new()),
                (2, 2, 0, String::new()),
                (4, 4, 1, " (1 suppressed)".to_string()),
                (8, 8, 3, " (3 suppressed)".to_string()),
                (16, 16, 7, " (7 suppressed)".to_string()),
            ]
        );
    }

    #[test]
    fn message_change_resets_cadence() {
        let mut throttle = LogThrottle::new();
        assert_eq!(
            throttle.record_display("err A"),
            Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            })
        );
        assert_eq!(
            throttle.record_display("err A"),
            Some(ThrottleEmission {
                occurrence: 2,
                suppressed: 0,
            })
        );
        assert_eq!(throttle.record_display("err A"), None);

        // Switching to a different message logs immediately and restarts 1/2/4/8 cadence.
        assert_eq!(
            throttle.record_display("err B"),
            Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            })
        );
        assert_eq!(
            throttle.record_display("err B"),
            Some(ThrottleEmission {
                occurrence: 2,
                suppressed: 0,
            })
        );
        assert_eq!(throttle.record_display("err B"), None);
        assert_eq!(
            throttle.record_display("err B"),
            Some(ThrottleEmission {
                occurrence: 4,
                suppressed: 1,
            })
        );

        // Switching back to the earlier message also starts fresh.
        assert_eq!(
            throttle.record_display("err A"),
            Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            })
        );
    }

    #[test]
    fn recovery_reset_restarts_cadence() {
        let mut throttle = LogThrottle::new();
        assert!(throttle.record_display("tick failed").is_some());
        assert!(throttle.record_display("tick failed").is_some());
        assert!(throttle.record_display("tick failed").is_none());

        throttle.reset();

        assert_eq!(
            throttle.record_display("tick failed"),
            Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            })
        );
        assert_eq!(
            throttle.record_display("tick failed"),
            Some(ThrottleEmission {
                occurrence: 2,
                suppressed: 0,
            })
        );
        assert_eq!(throttle.record_display("tick failed"), None);
        assert_eq!(
            throttle.record_display("tick failed"),
            Some(ThrottleEmission {
                occurrence: 4,
                suppressed: 1,
            })
        );
    }

    #[test]
    fn record_args_matches_equivalent_display_and_detects_differences() {
        let mut throttle = LogThrottle::new();
        assert_eq!(
            throttle.record_args(format_args!("code {}: {}", 7, "timeout")),
            Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            })
        );
        assert_eq!(
            throttle.record_display("code 7: timeout"),
            Some(ThrottleEmission {
                occurrence: 2,
                suppressed: 0,
            })
        );
        assert_eq!(
            throttle.record_args(format_args!("code {}: {}", 7, "timeout")),
            None
        );
        assert_eq!(
            throttle.record_args(format_args!("code {}: {}", 8, "timeout")),
            Some(ThrottleEmission {
                occurrence: 1,
                suppressed: 0,
            })
        );
    }
}
