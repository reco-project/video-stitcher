//! Fixed-budget coaster for tracker lifecycle transitions.
//!
//! Holds no position data itself; the tracker owns its last-known state
//! and asks the coaster whether it is allowed to keep coasting.

/// Non-fresh lifecycle state driven by [`Coaster`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoastStatus {
    /// No fresh measurement this frame, still within the coast budget.
    Coasting,
    /// Budget exhausted (or never tracked); the track is declared lost.
    Lost,
}

/// Frame-countdown that tracks time since the last fresh detection.
#[derive(Debug)]
pub(crate) struct Coaster {
    max_coast_frames: u32,
    frames_coasting: u32,
    ever_tracked: bool,
}

impl Coaster {
    /// Build a new coaster with a given coast budget in frames.
    ///
    /// A budget of `0` means no coasting allowed.
    pub(crate) fn new(max_coast_frames: u32) -> Self {
        Self {
            max_coast_frames,
            frames_coasting: 0,
            ever_tracked: false,
        }
    }

    /// Record a fresh accepted measurement this frame and reset the countdown.
    pub(crate) fn accept_fresh(&mut self) {
        self.frames_coasting = 0;
        self.ever_tracked = true;
    }

    /// Advance one frame without a fresh accepted measurement.
    pub(crate) fn step_without_fresh(&mut self) -> CoastStatus {
        if !self.ever_tracked {
            return CoastStatus::Lost;
        }
        if self.frames_coasting < self.max_coast_frames {
            self.frames_coasting += 1;
            CoastStatus::Coasting
        } else {
            self.frames_coasting = self.max_coast_frames;
            self.ever_tracked = false;
            CoastStatus::Lost
        }
    }

    /// Frames spent coasting since the last fresh measurement (0 while tracking).
    pub(crate) fn frames_coasting(&self) -> u32 {
        self.frames_coasting
    }

    /// Clear coasting history while preserving the configured coast budget.
    pub(crate) fn reset(&mut self) {
        let Self {
            max_coast_frames: _,
            frames_coasting,
            ever_tracked,
        } = self;
        *frames_coasting = 0;
        *ever_tracked = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coast_lifecycle_counts_resets_and_reacquires() {
        let mut c = Coaster::new(2);
        // Never tracked -> immediately Lost.
        assert_eq!(c.step_without_fresh(), CoastStatus::Lost);

        // Fresh -> coast within budget -> fresh resets countdown.
        c.accept_fresh();
        assert_eq!(c.frames_coasting(), 0);
        assert_eq!(c.step_without_fresh(), CoastStatus::Coasting);
        assert_eq!(c.frames_coasting(), 1);
        assert_eq!(c.step_without_fresh(), CoastStatus::Coasting);
        assert_eq!(c.frames_coasting(), 2);
        c.accept_fresh();
        assert_eq!(c.frames_coasting(), 0);

        // Exhaust budget -> Lost, then re-acquire via accept_fresh.
        assert_eq!(c.step_without_fresh(), CoastStatus::Coasting);
        assert_eq!(c.step_without_fresh(), CoastStatus::Coasting);
        assert_eq!(c.step_without_fresh(), CoastStatus::Lost);
        c.accept_fresh();
        assert_eq!(c.step_without_fresh(), CoastStatus::Coasting);
    }

    #[test]
    fn zero_budget_is_never_coasting() {
        let mut c = Coaster::new(0);
        c.accept_fresh();
        assert_eq!(c.step_without_fresh(), CoastStatus::Lost);
    }
}
