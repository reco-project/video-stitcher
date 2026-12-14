//! Data types for the calibration pipeline.
//!
//! Frame selection, optical provenance and independent alignment assessment.

use std::path::PathBuf;

use reco_core::calibration::Calibration;
use serde::{Deserialize, Serialize};

/// Tightly packed 8-bit luma plane for direct image calibration.
///
/// Calibration operates exclusively on luma (`Y`); callers with NV12, YUV420P,
/// or grayscale buffers can pass the Y plane directly without allocating or
/// deinterleaving chroma planes.
#[derive(Debug, Clone)]
pub struct LumaFrame {
    /// Tightly packed 8-bit luminance samples (`width * height` bytes).
    pub y: Vec<u8>,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Presentation or capture timestamp in microseconds.
    pub timestamp_us: i64,
}

impl LumaFrame {
    /// Validate dimensions and buffer length (`y.len() == width * height`).
    pub fn validate(&self) -> Result<(), crate::CalibrateError> {
        let expected_u64 = u64::from(self.width) * u64::from(self.height);
        if self.width == 0 || self.height == 0 || self.y.len() as u64 != expected_u64 {
            return Err(crate::CalibrateError::Alignment(format!(
                "invalid luma plane: {}x{} requires {} bytes, got {}",
                self.width,
                self.height,
                expected_u64,
                self.y.len(),
            )));
        }
        Ok(())
    }
}

impl From<reco_core::source::Yuv420pFrame> for LumaFrame {
    fn from(frame: reco_core::source::Yuv420pFrame) -> Self {
        Self {
            y: frame.y,
            width: frame.width,
            height: frame.height,
            timestamp_us: frame.timestamp_us,
        }
    }
}

/// Frame selection for video calibration; fitting uses one pair and verification uses the rest.
#[derive(Debug, Clone)]
pub struct CalibrationConfig {
    /// Number of synchronized pairs to sample, from 1 to 16.
    pub num_frames: usize,
    /// Seconds excluded at the start of both clips.
    pub skip_start_secs: f64,
    /// Seconds excluded at the end of both clips.
    pub skip_end_secs: f64,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            num_frames: 4,
            skip_start_secs: 0.0,
            skip_end_secs: 0.0,
        }
    }
}

impl CalibrationConfig {
    /// Reject invalid or unbounded sampling requests before I/O.
    #[cfg(feature = "io")]
    pub(crate) fn validate(&self) -> Result<(), crate::CalibrateError> {
        if !(1..=16).contains(&self.num_frames)
            || [self.skip_start_secs, self.skip_end_secs]
                .iter()
                .any(|x| !x.is_finite() || *x < 0.0)
        {
            return Err(crate::CalibrateError::InvalidConfig(
                "expected 1..=16 pairs and finite nonnegative skip durations".into(),
            ));
        }
        Ok(())
    }
}

/// Progress information for calibration operations.
#[derive(Debug, Clone)]
pub struct CalibrationProgress {
    /// Current calibration step.
    pub step: CalibrationStep,
    /// Human-readable detail about the current operation.
    pub detail: String,
}

#[cfg(feature = "io")]
impl CalibrationProgress {
    pub(crate) fn emit(
        on_progress: &mut dyn FnMut(&Self),
        step: CalibrationStep,
        detail: impl Into<String>,
    ) {
        on_progress(&Self {
            step,
            detail: detail.into(),
        });
    }
}

/// Steps in the calibration pipeline, ordered monotonically in execution order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CalibrationStep {
    /// Probing video metadata.
    Probing,
    /// Extracting audio for temporal sync.
    AudioSync,
    /// Extracting video frames.
    ExtractingFrames,
    /// Optimizing camera parameters.
    Optimizing,
}

impl std::fmt::Display for CalibrationStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Probing => write!(f, "Probing"),
            Self::AudioSync => write!(f, "AudioSync"),
            Self::ExtractingFrames => write!(f, "ExtractingFrames"),
            Self::Optimizing => write!(f, "Optimizing"),
        }
    }
}

// ── Lens Profile Types ────────────────────────────────────────────

/// How a lens profile was resolved during calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ProfileSource {
    /// Estimated from overlap for this calibration, not a reusable physical lens profile.
    Estimated,
    /// Explicitly supplied by the caller (with optional bounded `fx`/`k1`/`cy` trim when both profiles are supplied).
    Supplied,
}

/// Identifies the lens profile used for one camera during calibration.
///
/// Returned on [`CalibrationResult::left_lens_profile`] and
/// [`CalibrationResult::right_lens_profile`] so the GUI can display
/// the optical provenance without parsing logs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LensProfileInfo {
    /// Camera brand and model (e.g. "GoPro HERO10").
    pub camera: String,
    /// Lens mode or setting (e.g. "Linear 4K 16:9").
    pub lens: String,
    /// How the profile was resolved.
    pub source: ProfileSource,
    /// Path on disk, if loaded from a file.
    pub path: Option<PathBuf>,
}

/// Summary of a lens profile in the embedded database.
///
/// Returned by [`LensDatabase::search`](crate::lens_database::LensDatabase::search)
/// for populating a picker/dropdown in the GUI.
#[derive(Debug, Clone)]
pub struct LensProfileSummary {
    /// Camera brand and model (e.g. "GoPro HERO10").
    pub camera: String,
    /// Lens mode or setting (e.g. "Linear 4K 16:9").
    pub lens: String,
    /// Profile resolution width in pixels.
    pub width: u32,
    /// Profile resolution height in pixels.
    pub height: u32,
}

// ── Calibration Result ───────────────────────────────────────────

/// Vertical source-image band used for overlap verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OverlapBand {
    /// Upper vertical band (`y < 0.40`).
    Upper,
    /// Middle vertical band (`0.40 <= y < 0.65`).
    Middle,
    /// Lower vertical band (`y >= 0.65`).
    Lower,
}

impl OverlapBand {
    /// Human-readable lowercase band label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Upper => "upper",
            Self::Middle => "middle",
            Self::Lower => "lower",
        }
    }
}

/// Specific independent-verification gate that triggered manual review.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ReviewGate {
    /// No unused verification frame pairs were available.
    NoVerificationPairs,
    /// Too few verification pairs met all per-pair confirmation criteria.
    MajorityNotPassing {
        /// Number of verification pairs passing all per-pair checks.
        passing_pairs: usize,
        /// Total number of independent verification pairs checked.
        total_pairs: usize,
    },
    /// A verification pair had too few bidirectional overlap matches.
    InsufficientMatches {
        /// 1-based verification pair index.
        pair: usize,
        /// Measured match count on that pair.
        matches: usize,
        /// Minimum required match count.
        min_matches: usize,
    },
    /// A verification pair did not populate enough vertical overlap bands.
    InsufficientBandCoverage {
        /// 1-based verification pair index.
        pair: usize,
        /// Match counts in `[upper, middle, lower]` bands.
        bands: [usize; 3],
        /// Number of bands meeting `min_matches_per_band`.
        populated_bands: usize,
        /// Minimum required populated bands.
        min_bands: usize,
        /// Minimum matches required for a band to count as populated.
        min_matches_per_band: usize,
    },
    /// A verification pair exceeded a per-pair median residual limit.
    PairMedianExceeded {
        /// 1-based verification pair index.
        pair: usize,
        /// Measured match count on that pair.
        matches: usize,
        /// Measured median displacement in normalized pixels.
        median_pixels: f64,
        /// Maximum allowed median displacement in normalized pixels.
        max_median_pixels: f64,
    },
    /// A verification pair exceeded a per-pair p95 tail residual limit.
    PairP95Exceeded {
        /// 1-based verification pair index.
        pair: usize,
        /// Measured match count on that pair.
        matches: usize,
        /// Measured p95 displacement in normalized pixels.
        p95_pixels: f64,
        /// Maximum allowed p95 displacement in normalized pixels.
        max_p95_pixels: f64,
    },
    /// Aggregate median residual across verification pairs exceeded the limit.
    AggregateMedianExceeded {
        /// Median of per-pair medians in normalized pixels.
        median_pixels: f64,
        /// Maximum allowed aggregate median in normalized pixels.
        max_median_pixels: f64,
        /// Number of verification pairs in the aggregate pool.
        pool_pairs: usize,
    },
    /// Aggregate p95 residual across verification pairs exceeded the limit.
    AggregateP95Exceeded {
        /// Median of per-pair p95s in normalized pixels.
        p95_pixels: f64,
        /// Maximum allowed aggregate p95 in normalized pixels.
        max_p95_pixels: f64,
        /// Number of verification pairs in the aggregate pool.
        pool_pairs: usize,
    },
    /// One vertical band showed persistently elevated median error across pairs.
    BandMedianExceeded {
        /// Which vertical band triggered the override.
        band: OverlapBand,
        /// Median of per-pair band medians in normalized pixels.
        median_pixels: f64,
        /// Maximum allowed band median in normalized pixels.
        max_median_pixels: f64,
        /// Number of verification pairs contributing to this band.
        contributing_pairs: usize,
        /// Total number of verification pairs checked.
        total_pairs: usize,
    },
    /// One vertical band showed persistently elevated p95 tail error across pairs.
    BandP95Exceeded {
        /// Which vertical band triggered the override.
        band: OverlapBand,
        /// Median of per-pair band p95s in normalized pixels.
        p95_pixels: f64,
        /// Maximum allowed band p95 in normalized pixels.
        max_p95_pixels: f64,
        /// Number of verification pairs contributing to this band.
        contributing_pairs: usize,
        /// Total number of verification pairs checked.
        total_pairs: usize,
    },
}

/// Structured summary of why independent verification requested manual review.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewDiagnostics {
    /// Number of verification pairs meeting all per-pair confirmation criteria.
    pub passing_pairs: usize,
    /// Total number of independent verification pairs checked.
    pub total_pairs: usize,
    /// Failing confirmation gates with measured values and thresholds.
    pub failing_gates: Vec<ReviewGate>,
}

impl ReviewDiagnostics {
    /// Format a concise, user-facing explanation of the failing confirmation gates.
    pub fn format_reason(&self) -> String {
        if self.total_pairs == 0
            || self
                .failing_gates
                .iter()
                .any(|g| matches!(g, ReviewGate::NoVerificationPairs))
        {
            return "No independent verification pairs were checked (0 available). Inspect the seam before saving.".into();
        }

        let band_override_only = !self.failing_gates.is_empty()
            && self.failing_gates.iter().all(|g| {
                matches!(
                    g,
                    ReviewGate::BandMedianExceeded { .. } | ReviewGate::BandP95Exceeded { .. }
                )
            });

        let mut details = Vec::new();
        for gate in &self.failing_gates {
            match gate {
                ReviewGate::NoVerificationPairs | ReviewGate::MajorityNotPassing { .. } => {}
                ReviewGate::InsufficientMatches {
                    pair,
                    matches,
                    min_matches,
                } => details.push(format!(
                    "pair {pair} had {matches} matches ({min_matches} required)"
                )),
                ReviewGate::InsufficientBandCoverage {
                    pair,
                    bands,
                    populated_bands,
                    min_bands,
                    min_matches_per_band,
                } => details.push(format!(
                    "pair {pair} covered {populated_bands}/{min_bands} vertical bands (upper {}, middle {}, lower {}; need >= {min_matches_per_band} each)",
                    bands[0], bands[1], bands[2]
                )),
                ReviewGate::PairMedianExceeded {
                    pair,
                    matches,
                    median_pixels,
                    max_median_pixels,
                } => details.push(format!(
                    "pair {pair} ({matches} matches) had median error {} px (limit <= {max_median_pixels:.2} px)",
                    format_exceeded_value(*median_pixels, *max_median_pixels),
                )),
                ReviewGate::PairP95Exceeded {
                    pair,
                    matches,
                    p95_pixels,
                    max_p95_pixels,
                } => details.push(format!(
                    "pair {pair} ({matches} matches) had p95 error {} px (limit <= {max_p95_pixels:.2} px)",
                    format_exceeded_value(*p95_pixels, *max_p95_pixels),
                )),
                ReviewGate::AggregateMedianExceeded {
                    median_pixels,
                    max_median_pixels,
                    pool_pairs,
                } => details.push(format!(
                    "aggregate median error was {} px (limit <= {max_median_pixels:.2} px across {pool_pairs} pair(s))",
                    format_exceeded_value(*median_pixels, *max_median_pixels),
                )),
                ReviewGate::AggregateP95Exceeded {
                    p95_pixels,
                    max_p95_pixels,
                    pool_pairs,
                } => details.push(format!(
                    "aggregate p95 error was {} px (limit <= {max_p95_pixels:.2} px across {pool_pairs} pair(s))",
                    format_exceeded_value(*p95_pixels, *max_p95_pixels),
                )),
                ReviewGate::BandMedianExceeded {
                    band,
                    median_pixels,
                    max_median_pixels,
                    contributing_pairs,
                    total_pairs,
                } => details.push(format!(
                    "the {} band had median error {} px (limit <= {max_median_pixels:.2} px across {contributing_pairs}/{total_pairs} pairs)",
                    band.label(),
                    format_exceeded_value(*median_pixels, *max_median_pixels),
                )),
                ReviewGate::BandP95Exceeded {
                    band,
                    p95_pixels,
                    max_p95_pixels,
                    contributing_pairs,
                    total_pairs,
                } => details.push(format!(
                    "the {} band had p95 error {} px (limit <= {max_p95_pixels:.2} px across {contributing_pairs}/{total_pairs} pairs)",
                    band.label(),
                    format_exceeded_value(*p95_pixels, *max_p95_pixels),
                )),
            }
        }

        let header = format!(
            "{} of {} verification pairs passed",
            self.passing_pairs, self.total_pairs
        );
        if details.is_empty() {
            format!("{header}. Inspect the seam before saving.")
        } else if band_override_only {
            format!(
                "{header} overall, but {}. Inspect the seam before saving.",
                details.join("; ")
            )
        } else if self.passing_pairs * 2 > self.total_pairs {
            format!(
                "{header}, but {}. Inspect the seam before saving.",
                details.join("; ")
            )
        } else {
            format!(
                "{header}: {}. Inspect the seam before saving.",
                details.join("; ")
            )
        }
    }
}

/// Format a failing pixel error, extending decimals beyond 2 whenever 2-decimal
/// rounding would make `value > limit` appear equal to `limit`.
fn format_exceeded_value(value: f64, limit: f64) -> String {
    if value.is_finite() && limit.is_finite() && value > limit {
        for decimals in 2..=6 {
            let candidate = format!("{value:.decimals$}");
            if let Ok(rounded) = candidate.parse::<f64>()
                && rounded > limit
            {
                return candidate;
            }
        }
        return value.to_string();
    }
    format!("{value:.2}")
}

/// Whether independent overlap measurements support applying a candidate automatically.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CalibrationAssessment {
    /// Unused-frame overlap checks support the stitching alignment, not physical lens certification.
    Confirmed,
    /// The candidate requires explicit visual acceptance before applying or saving.
    NeedsReview {
        /// Actionable human-readable explanation of why automatic confirmation was unavailable.
        reason: String,
        /// Structured verification summary and failing gate details.
        diagnostics: ReviewDiagnostics,
    },
}

/// Measured alignment on an image pair not used for fitting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlapCheck {
    /// Bidirectionally verified patch correspondences.
    pub matches: usize,
    /// Match counts in upper, middle and lower source-image bands.
    pub bands: [usize; 3],
    /// Median displacement in pixels at a 960-pixel longest image edge.
    pub median_pixels: Option<f64>,
    /// 95th-percentile displacement in the same units.
    pub p95_pixels: Option<f64>,
}

/// A fitted calibration and its independent assessment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationResult {
    /// The fitted calibration. Consult `assessment` before applying or saving.
    pub calibration: Calibration,
    /// Pixel correspondences used to initialize fitting.
    pub total_matches: usize,
    /// Number of frame pairs used for fitting, excluding independent checks.
    pub frames_used: usize,
    /// Whether the independent overlap evidence permits automatic application.
    pub assessment: CalibrationAssessment,
    /// Per-pair independent measurements. These images never participate in fitting.
    pub overlap_checks: Vec<OverlapCheck>,
    /// Optical provenance for the left camera.
    pub left_lens_profile: Option<LensProfileInfo>,
    /// Optical provenance for the right camera.
    pub right_lens_profile: Option<LensProfileInfo>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_exceeded_value_extends_precision_when_two_decimals_tie_limit() {
        assert_eq!(format_exceeded_value(3.504, 3.50), "3.504");
        assert_eq!(format_exceeded_value(3.5004, 3.50), "3.5004");
        assert_eq!(format_exceeded_value(4.5, 4.0), "4.50");

        let diag = ReviewDiagnostics {
            passing_pairs: 2,
            total_pairs: 2,
            failing_gates: vec![ReviewGate::AggregateP95Exceeded {
                p95_pixels: 3.504,
                max_p95_pixels: 3.50,
                pool_pairs: 2,
            }],
        };
        let reason = diag.format_reason();
        assert!(
            reason.contains("3.504 px (limit <= 3.50 px across 2 pair(s))"),
            "expected extra precision in reason: {reason}"
        );
        assert!(
            !reason.contains("3.50 px (limit <= 3.50 px"),
            "failing measurement must not round to equal the limit: {reason}"
        );
    }
}
