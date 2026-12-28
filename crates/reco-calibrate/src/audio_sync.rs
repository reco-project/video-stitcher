//! Audio-based temporal synchronization via bandpass GCC-PHAT-β and clock-drift estimation.
//!
//! Computes sub-sample audio time offsets between two recordings using a 300–5000 Hz
//! frequency-domain bandpass filter, GCC-PHAT-β (`β = 0.8`) spectral weighting,
//! parabolic peak interpolation, and overlap-split consistency verification.

use realfft::RealFftPlanner;

/// Spectral whitening exponent for GCC-PHAT-β (`0.0` = plain xcorr, `1.0` = pure PHAT).
const PHAT_BETA: f64 = 0.8;
const BANDPASS_LO_HZ: f64 = 300.0;
const BANDPASS_HI_HZ: f64 = 5000.0;
/// Minimum peak-to-sidelobe ratio (in background standard deviations) to accept a match.
const MIN_PSR: f64 = 6.0;
const MIN_SPLIT_PSR: f64 = 3.5;
/// A near tie outside the ±15 ms guard band needs independent confirmation.
const MAX_COMPETING_RATIO: f64 = 0.65;
/// Bound the cost of refining distinct alignments in the time domain.
const MAX_COMPETITORS: usize = 5;
/// Ignore weak sidelobes even when a loud whistle dominates the PCM energy.
const MIN_COMPETING_RATIO: f64 = 0.2;
/// Sparse clicks can leave a moderate peak on each side of a weak lock.
const MIN_SYMMETRIC_RATIO: f64 = 0.35;
/// Below this support, phase drift makes waveform ratios unreliable.
const MIN_BLOCK_CORRELATION: f64 = 0.1;
/// Weak near ties need sustained support and a 15% lead in each half.
const MIN_SPLIT_CORRELATION: f64 = 0.04;
const MAX_SPLIT_SECONDARY_RATIO: f64 = 0.85;
/// Strong sustained echoes can compete even after whitening reduces their peak.
const MIN_SECONDARY_CORRELATION: f64 = 0.5;
/// A loop repeats across blocks in both microphones, even with different polarity.
const MIN_REPEAT_CORRELATION: f64 = 0.7;
/// Limit individual spectral lines to 20 dB above the passband mean.
const MAX_BIN_POWER_RATIO: f64 = 100.0;
const MAX_SECONDARY_RATIO: f64 = 0.7;
/// Ignore passband leakage more than 40 dB below the normalized input power.
const MIN_BAND_POWER_RATIO: f64 = 1e-4;
/// Require broadband support beyond a dominant line or band-edge leakage.
const MIN_BINS_WITH_TONE: f64 = 32.0;
/// A unit-variance sine puts half its power in each of two conjugate bins.
/// Allow for taper and up to a quarter cycle of bin misalignment after padding.
const DOMINANT_TONE_FRACTION: f64 = 2.0 / 3.0;
/// A handful of lags can give a spuriously small background variance.
const MIN_BACKGROUND_LAGS: usize = 32;
/// Maximum uncorroborated slope on a short baseline.
const MAX_SHORT_DRIFT: f64 = 100e-6;

/// Result of a single-window audio offset estimation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SyncResult {
    /// Offset in seconds. Positive means matching audio occurs later in the right recording.
    pub(crate) offset_secs: f64,
    /// Peak-to-sidelobe ratio (in sigma above background noise floor).
    pub(crate) confidence: f64,
}

/// Linear clock model `offset(t) = offset_0 + drift_ppm * 1e-6 * t` fit across multiple probes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClockSyncEstimate {
    /// Time offset at `t = 0` in seconds (positive = matching sound occurs later in right recording).
    pub(crate) offset_0_secs: f64,
    /// Relative clock drift in parts per million (`(offset(t2) - offset(t1)) / (t2 - t1) * 1e6`).
    pub(crate) drift_ppm: f64,
    /// Minimum confidence (PSR) across contributing probes.
    pub(crate) confidence: f64,
}

impl ClockSyncEstimate {
    /// Continuous temporal offset at overlap start (`aligned_frame = 0`), in seconds.
    ///
    /// The probe model `offset(t_L) = offset_0 + d * t_L` is anchored at left time `t_L = 0`:
    /// - When `offset_0_secs >= 0`, overlap starts at `(t_L = 0, t_R = offset_0)`,
    ///   so camera 1 skips `offset_0_secs` of leading media.
    /// - When `offset_0_secs < 0`, overlap starts at `(t_L = -offset_0 / (1 + d), t_R = 0)`,
    ///   so camera 0 skips `-offset_0_secs / (1 + d)` of leading media.
    #[cfg(any(feature = "io", test))]
    pub(crate) fn aligned_offset_secs(&self) -> f64 {
        if self.offset_0_secs < 0.0 {
            self.offset_0_secs / (1.0 + self.drift_ppm * 1e-6)
        } else {
            self.offset_0_secs
        }
    }

    /// Continuous temporal offset at overlap start, rounded to integer microseconds.
    #[cfg(any(feature = "io", test))]
    pub(crate) fn aligned_offset_us(&self) -> i64 {
        (self.aligned_offset_secs() * 1_000_000.0).round() as i64
    }

    /// Round the temporal offset at overlap start to the nearest video frame at `fps`.
    #[cfg(any(feature = "io", test))]
    pub(crate) fn offset_frames_rounded(&self, fps: f64) -> i64 {
        (self.aligned_offset_secs() * fps).round() as i64
    }
}

/// One time-stamped audio sync probe used for drift fitting.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DriftProbe {
    /// Center time of the probe window in the left recording (seconds).
    pub(crate) time_secs: f64,
    /// Measured offset at `time_secs` (seconds).
    pub(crate) offset_secs: f64,
    /// Peak-to-sidelobe ratio (sigma).
    pub(crate) confidence: f64,
}

/// Errors from audio synchronization.
#[derive(Debug, thiserror::Error)]
pub(crate) enum SyncError {
    /// One or both audio signals are empty or sample rate is invalid.
    #[error("empty audio signal")]
    EmptyAudio,
    /// A constant or near-silent signal has no temporal information.
    #[error("audio has no varying signal for synchronization")]
    NoSignal,
    /// Cross-correlation does not identify a distinct shared event.
    #[error("audio correlation has no distinct matching offset")]
    Ambiguous,
    /// Later probes agree, but the initial offset still needs an earlier check.
    #[error("later audio probes conflict with the initial offset")]
    UnconfirmedStart(ClockSyncEstimate),
    /// FFT computation failed.
    #[error("FFT error: {0}")]
    FftError(String),
}

/// Estimate sub-sample temporal offset between two mono PCM buffers using
/// 300–5000 Hz bandpass GCC-PHAT-β (`β = 0.8`) and parabolic peak interpolation.
///
/// Positive `offset_secs` means the matching sound occurs later in `right` than in `left`.
pub(crate) fn estimate_audio_offset(
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
) -> Result<SyncResult, SyncError> {
    if left.is_empty() || right.is_empty() || sample_rate == 0 {
        return Err(SyncError::EmptyAudio);
    }
    let sr = f64::from(sample_rate);
    let (mut left_f, left_rms) = normalized(left).ok_or(SyncError::NoSignal)?;
    let (mut right_f, right_rms) = normalized(right).ok_or(SyncError::NoSignal)?;

    // Smoothly cap minimum overlap at half the shorter clip (up to 1.0 s) so short
    // clips near 1.0 s always retain a wide background lag window for PSR estimation.
    let min_len = left_f.len().min(right_f.len());
    let min_overlap = (min_len / 2).min(sample_rate as usize).max(1);
    let peak = gcc_phat_peak(&left_f, &right_f, sr, min_overlap, left_rms * right_rms)?;
    if peak.psr < MIN_PSR {
        return Err(SyncError::Ambiguous);
    }
    let radius = i64::from(sample_rate / 500);
    let competitors = peak.competitors(radius);
    drop(peak.corr);
    let near_tie = competitors
        .first()
        .is_some_and(|c| c.ratio >= MAX_COMPETING_RATIO);
    let block_len = (sample_rate as usize / 10).max(2);
    let min_period = i64::from(sample_rate.div_ceil(50)); // 20 ms
    let (ov_l0, ov_r0, ov_len) = overlap_slice(left_f.len(), right_f.len(), peak.lag);
    // Jitter and tapering can push even the strongest harmonic below the
    // competitor cutoff. Look for repeated coincident clicks in the PCM too.
    let mut clicks = (0..ov_len).filter(|&i| {
        click_range(&left_f, ov_l0 + i).is_some() && click_range(&right_f, ov_r0 + i).is_some()
    });
    let mut verify_broadband = clicks
        .next()
        .is_some_and(|first| clicks.any(|i| i - first >= min_period as usize));
    let mut compare_halves = Vec::new();
    if !competitors.is_empty() {
        // Harmonic interference can repeat in both microphones without
        // producing a second plausible alignment of the shared audio.
        if filter_and_check_loop(&mut left_f, &mut right_f, sr, block_len)? {
            return Err(SyncError::Ambiguous);
        }
        // Clipping can shift a whistle's peak relative to the broadband
        // audio. Refine waveform support within 2 ms of each GCC candidate.
        let support = |lag: i64| {
            (lag - radius..=lag + radius)
                .map(|t| block_correlation(&left_f, &right_f, t, block_len).abs())
                .fold(0.0, f64::max)
        };
        let primary = support(peak.lag);
        for (index, c) in competitors.iter().enumerate() {
            // A nearby whistle sidelobe can outrank the true period. The
            // stronger broadband alignment can be on either side of the peak.
            let mut secondary = support(peak.lag + c.period);
            let mirror = peak.lag - c.period;
            if peak.lags.contains(&mirror) {
                secondary = secondary.max(support(mirror));
            }
            let symmetric = c.mirror_ratio >= MIN_COMPETING_RATIO;
            let contested = c.ratio >= MAX_COMPETING_RATIO
                || symmetric
                || secondary >= MIN_SECONDARY_CORRELATION;
            let close = secondary >= MAX_SECONDARY_RATIO * primary;
            // Drift can drive both correlations close to zero. Their ordering
            // alone cannot veto a distinct peak verified in both splits.
            if secondary >= MIN_BLOCK_CORRELATION && (secondary >= primary || (contested && close))
            {
                return Err(SyncError::Ambiguous);
            }
            // In a short click train each adjacent period loses a click.
            // Together the two sidelobes can still rival the winning peak.
            let weak_period = c.period.abs() >= min_period && primary < MIN_BLOCK_CORRELATION;
            verify_broadband |= weak_period && symmetric;
            let weak_pair = weak_period && c.ratio.min(c.mirror_ratio) >= MIN_SYMMETRIC_RATIO;
            let contested_peak = (symmetric && c.ratio + c.mirror_ratio >= 1.0)
                || (near_tie && (primary < MIN_BLOCK_CORRELATION || close));
            if weak_pair || (index == 0 && contested_peak) {
                compare_halves.push((c.period, symmetric));
            }
        }
    }

    // Split the actual overlapping region into two halves and verify both independently
    // agree within ±15 ms so a single transient or periodic signal cannot pass.
    let half = ov_len / 2;
    if half < (sample_rate as usize).div_ceil(4) {
        return Err(SyncError::Ambiguous);
    }
    let tol = (sample_rate as u64 * 15 / 1000).max(1);
    // Jitter can leave only a harmonic above the full-window threshold.
    // Keep each potential fundamental separate so both halves must agree.
    let mut periods: Vec<_> = competitors
        .iter()
        .flat_map(|c| (1..=4).map(move |divisor| c.period.abs() / divisor))
        .filter(|&period| period >= min_period)
        .collect();
    // Near ties need an independent lock in both halves.
    let min_split_psr = if near_tie { MIN_PSR } else { MIN_SPLIT_PSR };
    for h in 0..2 {
        let l0 = ov_l0 + h * half;
        let r0 = ov_r0 + h * half;
        // Recheck the original PCM so each split gets its own taper and
        // spectral leakage checks, independent of the full-window filter.
        let (l_norm, l_rms) = normalized(&left[l0..l0 + half]).ok_or(SyncError::Ambiguous)?;
        let (r_norm, r_rms) = normalized(&right[r0..r0 + half]).ok_or(SyncError::Ambiguous)?;
        let sub = gcc_phat_peak(&l_norm, &r_norm, sr, 1, l_rms * r_rms)?;
        if sub.psr < min_split_psr || sub.lag.unsigned_abs() > tol {
            return Err(SyncError::Ambiguous);
        }
        // The same period must recur independently in both halves.
        periods.retain(|&period| sub.recurs(period));
        for &(period, symmetric) in &compare_halves {
            let x = &left_f[l0..l0 + half];
            let y = &right_f[r0..r0 + half];
            // Compare the same samples under both alignments. Trimming only
            // the competitor can make an extra click look like confirmation.
            let (l, r, n) = overlap_slice(half, half, period);
            let support = |a, b| block_correlation(&x[a..a + n], &y[b..b + n], 0, block_len).abs();
            // An arbitrarily small advantage in two noisy halves cannot
            // distinguish adjacent periods of a sparse click train.
            let winner = support(l, l).min(support(r, r));
            // The stronger adjacent period can differ between halves.
            // Swapping the offsets tests the mirror on the same overlap.
            let mut other = support(l, r);
            if symmetric {
                other = other.max(support(r, l));
            }
            if winner < MIN_SPLIT_CORRELATION || other > MAX_SPLIT_SECONDARY_RATIO * winner {
                return Err(SyncError::Ambiguous);
            }
        }
    }

    if !periods.is_empty() {
        return Err(SyncError::Ambiguous);
    }

    if verify_broadband {
        // A click train can win both splits at the same wrong lag. Remove
        // outliers before filtering so their ringing cannot confirm the peak.
        let suppress = |samples: &[f32]| {
            let (mut pcm, _) = normalized(samples)?;
            let clicks: Vec<_> = (0..pcm.len())
                .filter_map(|i| click_range(&pcm, i))
                .collect();
            for click in clicks {
                pcm[click].fill(0.0);
            }
            Some(pcm)
        };
        let x = suppress(left).ok_or(SyncError::Ambiguous)?;
        let y = suppress(right).ok_or(SyncError::Ambiguous)?;
        let clean = gcc_phat_peak(&x, &y, sr, min_overlap, left_rms * right_rms)?;
        if clean.psr < MIN_PSR || (clean.lag - peak.lag).abs() > radius {
            return Err(SyncError::Ambiguous);
        }
    }

    let offset_secs = (peak.lag as f64 + peak.delta) / sr;
    let psr = peak.psr;
    log::info!("audio sync (GCC-PHAT-β): offset={offset_secs:.4}s (PSR={psr:.1}σ)");
    Ok(SyncResult {
        offset_secs,
        confidence: psr,
    })
}

/// Convenience wrapper converting `i16` PCM slices to `f32` and estimating offset.
#[cfg(feature = "io")]
pub(crate) fn estimate_audio_offset_i16(
    left: &[i16],
    right: &[i16],
    sample_rate: u32,
) -> Result<SyncResult, SyncError> {
    let lf: Vec<f32> = left.iter().map(|&s| f32::from(s) / 32768.0).collect();
    let rf: Vec<f32> = right.iter().map(|&s| f32::from(s) / 32768.0).collect();
    estimate_audio_offset(&lf, &rf, sample_rate)
}

/// Fit `offset(t) = offset_0 + drift_ppm * 1e-6 * t` with the initial lock first.
///
/// Discard a single outlier only if the remaining probes agree. PSR measures
/// local correlation strength and cannot distinguish competing clock models.
pub(crate) fn fit_clock_drift(probes: &[DriftProbe]) -> Result<ClockSyncEstimate, SyncError> {
    if has_non_finite_probe(probes) {
        return Err(SyncError::Ambiguous);
    }
    // A repeated observation cannot corroborate a model, even after exclusion.
    if probes
        .iter()
        .enumerate()
        .any(|(i, p)| probes[..i].iter().any(|q| p.time_secs == q.time_secs))
    {
        return Err(SyncError::Ambiguous);
    }
    let fit = fit_all(probes);
    if probes.len() < 4 || fit.as_ref().is_ok_and(|est| est.drift_ppm != 0.0) {
        return fit;
    }
    // Distinguishing slow drift from a plausible constant needs tighter
    // leave-one-out predictions than recovering from a failed fit.
    let tolerance = if fit.is_ok() {
        TIGHT_JITTER_SECS
    } else {
        JITTER_SECS
    };
    let mut stationary_exclusion = None;
    let mut candidate = None;
    for i in 0..probes.len() {
        let mut subset = probes.to_vec();
        subset.swap_remove(i);
        let Ok(est) = fit_probes(&subset, false, tolerance) else {
            continue;
        };
        if fit.is_ok() {
            // Even a slow clock can accumulate a frame of error. Only
            // flatten a verified line if the inliers fit a constant too.
            let constant = fit_constant(&subset);
            if est.drift_ppm.abs() <= MAX_SHORT_DRIFT * 1e6
                && subset
                    .iter()
                    .all(|p| (p.offset_secs - constant.offset_0_secs).abs() <= TIGHT_JITTER_SECS)
            {
                if corroborates_short_drift(&subset, 0.0) {
                    // Prefer any subset that retains the initial lock.
                    stationary_exclusion = Some((i, constant));
                }
                continue;
            }
            if !corroborates_short_drift(&subset, est.drift_ppm * 1e-6) {
                continue;
            }
        } else if est.drift_ppm == 0.0 && !corroborates_short_drift(&subset, 0.0) {
            // A suppressed slope can hide drift over the omitted interval.
            continue;
        }
        if candidate.replace((i, est)).is_some() {
            return Err(SyncError::Ambiguous);
        }
    }
    match candidate.or(stationary_exclusion) {
        // Three later windows can all fall after a persistent timing step.
        Some((0, est)) => Err(SyncError::UnconfirmedStart(est)),
        Some((_, est)) => Ok(est),
        None => Err(SyncError::Ambiguous),
    }
}

/// Timing uncertainty when comparing adjacent clock probes.
pub(crate) const INTERVAL_JITTER_SECS: f64 = 0.0005;

fn corroborates_short_drift(probes: &[DriftProbe], slope: f64) -> bool {
    if probes.len() < 3 {
        return false;
    }
    // Probes arrive in search order. A packet step can pass the residual
    // check but leaves one interval flat. Allow half a millisecond of
    // timing uncertainty for directional drift, which matters most on
    // short intervals. A stationary clock still needs every interval within 100 ppm.
    let mut ordered = probes.to_vec();
    ordered.sort_unstable_by(|a, b| a.time_secs.total_cmp(&b.time_secs));
    ordered.windows(2).all(|pair| {
        let dt = pair[1].time_secs - pair[0].time_secs;
        let change = pair[1].offset_secs - pair[0].offset_secs;
        let error = (change - slope * dt).abs();
        if slope.abs() > MAX_SHORT_DRIFT {
            change * slope > 0.0 && error <= MAX_SHORT_DRIFT * dt + INTERVAL_JITTER_SECS
        } else {
            error <= MAX_SHORT_DRIFT * dt
        }
    })
}

fn fit_all(probes: &[DriftProbe]) -> Result<ClockSyncEstimate, SyncError> {
    // When both intervals move beyond the stationary range, require
    // leave-one-out to validate the slope. A packet step leaves one
    // interval flat. Subsets still need the tighter interval test.
    if let &[a, b, c] = probes {
        let mut ordered = [a, b, c];
        ordered.sort_unstable_by(|a, b| a.time_secs.total_cmp(&b.time_secs));
        let [first, mid, last] = ordered;
        let early = mid.offset_secs - first.offset_secs;
        let late = last.offset_secs - mid.offset_secs;
        let moving = early.abs() > MAX_SHORT_DRIFT * (mid.time_secs - first.time_secs)
            && late.abs() > MAX_SHORT_DRIFT * (last.time_secs - mid.time_secs);
        if moving && early * late < 0.0 {
            return Err(SyncError::Ambiguous);
        }
        let est = fit_probes(probes, moving, JITTER_SECS)?;
        // Without a fourth window, a late step can pull the coarse
        // constant across a frame boundary despite a confirmed start.
        if est.drift_ppm == 0.0
            && early.abs() <= TIGHT_JITTER_SECS
            && late.abs() > TIGHT_JITTER_SECS
        {
            return Ok(fit_constant(&[first]));
        }
        return Ok(est);
    }
    fit_probes(probes, false, JITTER_SECS)
}

// A fixed offset can absorb packet jitter. A slope extrapolates it,
// so require leave-one-out predictions within half a frame at 60 fps.
const JITTER_SECS: f64 = 0.025;
const TIGHT_JITTER_SECS: f64 = 0.005;
const DRIFT_TOLERANCE_SECS: f64 = 0.5 / 60.0;

/// A later model must predict the independent early window before it can
/// replace the initial lock. Even a constant must pass the tighter drift test.
#[cfg(feature = "io")]
pub(crate) fn confirm_later_clock(probes: &[DriftProbe]) -> Result<ClockSyncEstimate, SyncError> {
    fit_probes(probes, false, DRIFT_TOLERANCE_SECS)
}

fn fit_constant(probes: &[DriftProbe]) -> ClockSyncEstimate {
    ClockSyncEstimate {
        offset_0_secs: probes.iter().map(|p| p.offset_secs).sum::<f64>() / probes.len() as f64,
        drift_ppm: 0.0,
        confidence: probes
            .iter()
            .map(|p| p.confidence)
            .fold(f64::INFINITY, f64::min),
    }
}

fn has_non_finite_probe(probes: &[DriftProbe]) -> bool {
    probes.iter().any(|p| {
        !p.time_secs.is_finite() || !p.offset_secs.is_finite() || !p.confidence.is_finite()
    })
}

fn fit_probes(
    probes: &[DriftProbe],
    require_slope: bool,
    slow_tolerance: f64,
) -> Result<ClockSyncEstimate, SyncError> {
    const MAX_DRIFT: f64 = 500e-6;
    const UNCONFIRMED_BASELINE_SECS: f64 = 60.0;
    const FULL_BASELINE_SECS: f64 = 180.0;

    if probes.is_empty() || has_non_finite_probe(probes) {
        return Err(SyncError::Ambiguous);
    }
    let n = probes.len() as f64;
    let mean_t = probes.iter().map(|p| p.time_secs).sum::<f64>() / n;
    let constant = fit_constant(probes);
    let mean_o = constant.offset_0_secs;
    if !mean_t.is_finite() || !mean_o.is_finite() || !constant.confidence.is_finite() {
        return Err(SyncError::Ambiguous);
    }
    let (mut earliest, mut latest) = (mean_t, mean_t);
    let mut num = 0.0;
    let mut den = 0.0;
    for p in probes {
        earliest = earliest.min(p.time_secs);
        latest = latest.max(p.time_secs);
        let dt = p.time_secs - mean_t;
        num += dt * (p.offset_secs - mean_o);
        den += dt * dt;
    }
    let baseline = latest - earliest;
    if !baseline.is_finite() || !num.is_finite() || !den.is_finite() {
        return Err(SyncError::Ambiguous);
    }
    let fit_slope = baseline >= FULL_BASELINE_SECS
        || require_slope
        || (baseline >= UNCONFIRMED_BASELINE_SECS && num.abs() <= MAX_SHORT_DRIFT * den)
        || (den > 0.0 && corroborates_short_drift(probes, num / den));
    let slope = if fit_slope { num / den } else { 0.0 };
    // An exact boundary fit can round just beyond the limit when subtracting offsets.
    if !slope.is_finite() || slope.abs() > MAX_DRIFT + f64::EPSILON {
        return Err(SyncError::Ambiguous);
    }
    let slope = slope.clamp(-MAX_DRIFT, MAX_DRIFT);
    let (parameters, tolerance) = if !fit_slope {
        (1, slow_tolerance)
    } else if slope.abs() <= MAX_SHORT_DRIFT {
        (2, DRIFT_TOLERANCE_SECS.min(slow_tolerance))
    } else {
        (2, DRIFT_TOLERANCE_SECS)
    };
    if probes.len() > parameters {
        // Dividing the OLS residual by (1 - leverage) gives the error when
        // predicting this probe from all the others. Endpoints have high
        // leverage and can otherwise move the fitted line nearly undetected.
        for p in probes {
            let dt = p.time_secs - mean_t;
            let leverage = 1.0 / n + if fit_slope { dt * dt / den } else { 0.0 };
            let residual = p.offset_secs - mean_o - slope * dt;
            if !leverage.is_finite()
                || !residual.is_finite()
                || residual.abs() > tolerance * (1.0 - leverage)
            {
                return Err(SyncError::Ambiguous);
            }
        }
    }
    let offset_0_secs = mean_o - slope * mean_t;
    let drift_ppm = slope * 1e6;
    if !slope.is_finite() || !offset_0_secs.is_finite() || !drift_ppm.is_finite() {
        return Err(SyncError::Ambiguous);
    }
    Ok(ClockSyncEstimate {
        offset_0_secs,
        drift_ppm,
        ..constant
    })
}

fn overlap_slice(left_len: usize, right_len: usize, lag: i64) -> (usize, usize, usize) {
    if lag >= 0 {
        let r0 = (lag as usize).min(right_len);
        let len = left_len.min(right_len.saturating_sub(r0));
        (0, r0, len)
    } else {
        let l0 = lag.unsigned_abs() as usize;
        let l0 = l0.min(left_len);
        let len = right_len.min(left_len.saturating_sub(l0));
        (l0, 0, len)
    }
}

fn passband(sr: f64, fft_len: usize) -> (usize, usize) {
    // Tiny test sample rates use all non-DC bins.
    if sr < 12_000.0 {
        return (1, fft_len / 2);
    }
    let bin_hz = sr / fft_len as f64;
    (
        (BANDPASS_LO_HZ / bin_hz).ceil() as usize,
        (BANDPASS_HI_HZ / bin_hz).floor() as usize,
    )
}

/// Keep only the synchronization band for waveform comparisons. A loop
/// must also sustain the same period in both filtered recordings.
fn filter_and_check_loop(
    left: &mut [f64],
    right: &mut [f64],
    sr: f64,
    block_len: usize,
) -> Result<bool, SyncError> {
    let min_period = (sr / 50.0).ceil() as usize; // 20 ms
    let max_period = left.len().min(right.len()) / 2;
    let mut planner = RealFftPlanner::new();
    let mut period = None;
    for (index, signal) in [left, right].into_iter().enumerate() {
        let n = signal.len();
        let len = (n + max_period).next_power_of_two();
        let fft = planner.plan_fft_forward(len);
        let ifft = planner.plan_fft_inverse(len);
        let mut buf = vec![0.0; len];
        buf[..n].copy_from_slice(signal);
        let mut spectrum = fft.make_output_vec();
        fft.process(&mut buf, &mut spectrum)
            .map_err(|e| SyncError::FftError(e.to_string()))?;
        let (lo, hi) = passband(sr, len);
        spectrum[..lo].fill(Default::default());
        spectrum[hi + 1..].fill(Default::default());

        if index == 0 {
            let mut power = spectrum
                .iter()
                .map(|bin| bin.norm_sqr().into())
                .collect::<Vec<_>>();
            ifft.process(&mut power, &mut buf)
                .map_err(|e| SyncError::FftError(e.to_string()))?;
            // Compare against the in-band energy expected over the overlap.
            // FFT scaling cancels against the zero-lag autocorrelation.
            let mut best = MIN_REPEAT_CORRELATION * buf[0] / n as f64;
            for (lag, &value) in buf.iter().enumerate().take(max_period + 1).skip(min_period) {
                let score = value / (n - lag) as f64;
                if score > best {
                    best = score;
                    period = Some(lag);
                }
            }
        }

        // Preserve the original spectrum when finding the period above.
        // For confirmation and path comparisons, limit narrow tones that
        // can otherwise dominate every block in both recordings.
        let band = &mut spectrum[lo..=hi];
        let mean_power = band.iter().map(|bin| bin.norm_sqr()).sum::<f64>() / band.len() as f64;
        let cap = MAX_BIN_POWER_RATIO * mean_power;
        for bin in band {
            let power = bin.norm_sqr();
            if power > cap {
                *bin *= (cap / power).sqrt();
            }
        }
        ifft.process(&mut spectrum, &mut buf)
            .map_err(|e| SyncError::FftError(e.to_string()))?;
        signal.copy_from_slice(&buf[..n]);
        if let Some(lag) = period
            && block_correlation(signal, signal, lag as i64, block_len) < MIN_REPEAT_CORRELATION
        {
            period = None;
        }
    }
    Ok(period.is_some())
}

/// Median normalized correlation across 100 ms passband blocks. Isolated
/// clicks and whistles must not outweigh the rest of the recording.
fn block_correlation(left: &[f64], right: &[f64], lag: i64, block_len: usize) -> f64 {
    let (l, r, len) = overlap_slice(left.len(), right.len(), lag);
    let mut blocks = Vec::with_capacity(len.div_ceil(block_len));
    for start in (0..len).step_by(block_len) {
        let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
        for i in start..(start + block_len).min(len) {
            let x = left[l + i];
            let y = right[r + i];
            xy += x * y;
            xx += x * x;
            yy += y * y;
        }
        if xx + yy > 1e-12 {
            blocks.push(xy / (xx * yy).sqrt().max(1e-12));
        }
    }
    if blocks.is_empty() {
        return 0.0;
    }
    blocks.sort_unstable_by(f64::total_cmp);
    0.5 * (blocks[(blocks.len() - 1) / 2] + blocks[blocks.len() / 2])
}

// Normalized PCM has unit RMS. Require quiet flanks around the entire
// click so zero crossings within a sustained whistle do not split it up.
fn click_range(pcm: &[f64], start: usize) -> Option<std::ops::Range<usize>> {
    const MAX_WIDTH: usize = 32; // 2 ms at 16 kHz
    const FLANK: usize = 4;
    let peak = pcm[start].abs();
    let quiet = |samples: &[f64]| samples.iter().all(|s| 3.0 * s.abs() < peak);
    if peak <= 5.0 || !quiet(&pcm[start.saturating_sub(FLANK)..start]) {
        return None;
    }
    (start + 1..=(start + MAX_WIDTH).min(pcm.len()))
        .find(|&end| quiet(&pcm[end..(end + FLANK).min(pcm.len())]))
        .map(|end| start..end)
}

fn normalized(samples: &[f32]) -> Option<(Vec<f64>, f64)> {
    let mut v: Vec<_> = samples.iter().map(|&s| f64::from(s)).collect();
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let std = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
    if std > 1e-10 {
        v.iter_mut().for_each(|x| *x = (*x - mean) / std);
        Some((v, std))
    } else {
        None
    }
}

fn taper_len(n: usize) -> usize {
    (n / 20).max(1)
}

/// Apply a 10% Tukey cosine taper to suppress rectangular window-edge leakage
/// under PHAT spectral whitening (which otherwise creates an artificial `lag = 0`
/// peak on strictly periodic signals).
fn apply_tukey_taper(buf: &mut [f64]) {
    let n = buf.len();
    let edge = taper_len(n);
    if n < 2 * edge {
        return;
    }
    let scale = std::f64::consts::PI / edge as f64;
    for i in 0..edge {
        let w = 0.5 * (1.0 - (scale * i as f64).cos());
        buf[i] *= w;
        buf[n - 1 - i] *= w;
    }
}

struct Peak {
    lag: i64,
    delta: f64,
    psr: f64,
    corr: Vec<f64>,
    lags: std::ops::RangeInclusive<i64>,
    guard: u64,
}

struct Competitor {
    period: i64,
    ratio: f64,
    mirror_ratio: f64,
}

impl Peak {
    fn value(&self, lag: i64) -> f64 {
        self.corr[lag.rem_euclid(self.corr.len() as i64) as usize]
    }

    fn competitors(&self, radius: i64) -> Vec<Competitor> {
        let peak = self.value(self.lag);
        let mut candidates: Vec<_> = self
            .lags
            .clone()
            .filter(|&lag| {
                let value = self.value(lag);
                lag.abs_diff(self.lag) > self.guard
                    && value >= MIN_COMPETING_RATIO * peak
                    && (lag == *self.lags.start() || value >= self.value(lag - 1))
                    && (lag == *self.lags.end() || value >= self.value(lag + 1))
            })
            .collect();
        candidates.sort_unstable_by(|&a, &b| self.value(b).total_cmp(&self.value(a)));
        let mut distinct: Vec<Competitor> = Vec::new();
        for lag in candidates {
            let period = lag - self.lag;
            // Both signs are tested together. Keep refinement windows disjoint.
            if distinct
                .iter()
                .any(|c| (period.abs() - c.period.abs()).abs() <= 2 * radius)
            {
                continue;
            }
            let mirror = self.lag - period;
            distinct.push(Competitor {
                period,
                ratio: self.value(lag) / peak,
                mirror_ratio: if self.lags.contains(&mirror) {
                    self.value(mirror) / peak
                } else {
                    0.0
                },
            });
            if distinct.len() == MAX_COMPETITORS {
                break;
            }
        }
        distinct
    }

    fn recurs(&self, period: i64) -> bool {
        // Jitter can spread a click across samples or move the strongest
        // pair to a harmonic. Allow three samples around each predicted lag.
        let ratio = |lag: i64| {
            (lag - 3..=lag + 3)
                .filter(|t| self.lags.contains(t))
                .map(|t| self.value(t) / self.value(self.lag))
                .fold(0.0, f64::max)
        };
        let pair = |p| ratio(self.lag - p).min(ratio(self.lag + p));
        let first = pair(period);
        // An isolated echo can produce one pair. Weaker pairs need a
        // harmonic above the split noise floor, especially under drift.
        let floor = MIN_PSR / self.psr;
        first >= MAX_COMPETING_RATIO
            || (first >= floor && (pair(2 * period) >= floor || pair(3 * period) >= floor))
    }
}

/// Bandpass GCC-PHAT-β cross-correlation.
fn gcc_phat_peak(
    left: &[f64],
    right: &[f64],
    sr: f64,
    min_overlap: usize,
    input_power: f64,
) -> Result<Peak, SyncError> {
    let min_len = left
        .len()
        .checked_add(right.len())
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| SyncError::FftError("signal length overflow".into()))?;
    let fft_len = min_len.next_power_of_two().max(8);

    let mut planner = RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(fft_len);
    let ifft = planner.plan_fft_inverse(fft_len);

    let mut l_buf = vec![0.0_f64; fft_len];
    l_buf[..left.len()].copy_from_slice(left);
    apply_tukey_taper(&mut l_buf[..left.len()]);
    let mut l_spec = fft.make_output_vec();
    fft.process(&mut l_buf, &mut l_spec)
        .map_err(|e| SyncError::FftError(e.to_string()))?;

    let mut r_buf = vec![0.0_f64; fft_len];
    r_buf[..right.len()].copy_from_slice(right);
    apply_tukey_taper(&mut r_buf[..right.len()]);
    let mut r_spec = fft.make_output_vec();
    fft.process(&mut r_buf, &mut r_spec)
        .map_err(|e| SyncError::FftError(e.to_string()))?;

    let (k_lo, k_hi) = passband(sr, fft_len);

    // Cross-power spectrum G = R * conj(L), weighted by GCC-PHAT-beta within [k_lo..=k_hi].
    let mut max_mag = 0.0_f64;
    let mut band_power = 0.0;
    let mut peak_bin = k_lo;
    for k in k_lo..=k_hi {
        let (rr, ri) = (r_spec[k].re, r_spec[k].im);
        let (lr, li) = (l_spec[k].re, l_spec[k].im);
        let re = rr * lr + ri * li;
        let im = ri * lr - rr * li;
        r_spec[k].re = re;
        r_spec[k].im = im;
        let mag = re.hypot(im);
        band_power += mag;
        if mag > max_mag {
            max_mag = mag;
            peak_bin = k;
        }
    }
    if max_mag <= 1e-18 {
        return Err(SyncError::NoSignal);
    }
    // Whitening can turn leakage from a below-band tone into a sharp peak.
    // The FFT is unscaled and one-sided, and both inputs have unit variance.
    let full_power = 0.5 * fft_len as f64 * (left.len() as f64 * right.len() as f64).sqrt();
    // Discount shared rumble an octave below the passband, but never
    // lower the threshold through the noise floor of 16-bit PCM.
    let rumble = (1..k_lo / 2)
        .map(|k| (l_spec[k].norm_sqr() * r_spec[k].norm_sqr()).sqrt())
        .sum::<f64>();
    let quantization = (1.0 / 32768.0_f64).powi(2) / input_power;
    let min_power = (MIN_BAND_POWER_RATIO * (full_power - rumble))
        .max(quantization.min(MIN_BAND_POWER_RATIO) * full_power);
    if band_power < min_power {
        return Err(SyncError::Ambiguous);
    }
    let narrowband = band_power < MIN_BINS_WITH_TONE * max_mag;
    // Each microphone can contribute a different line. Suppress up to two
    // before whitening, with the taper duration setting the leakage width.
    for _ in 0..2 {
        if band_power >= MIN_BINS_WITH_TONE * max_mag {
            break;
        }
        let radius = fft_len.div_ceil(taper_len(left.len().min(right.len())));
        let start = peak_bin.saturating_sub(radius).max(k_lo);
        let end = (peak_bin + radius).min(k_hi);
        r_spec[start..=end].fill(Default::default());
        band_power = 0.0;
        max_mag = 0.0;
        for (i, bin) in r_spec[k_lo..=k_hi].iter().enumerate() {
            let mag = bin.norm();
            band_power += mag;
            if mag > max_mag {
                max_mag = mag;
                peak_bin = k_lo + i;
            }
        }
    }
    if band_power < min_power || band_power < MIN_BINS_WITH_TONE * max_mag {
        return Err(SyncError::Ambiguous);
    }
    // Compare the line amplitude with the unpadded signal lengths. Zero
    // padding changes the bin spacing but not a sinusoid's peak amplitude.
    let max_bin_power =
        (0.5 * DOMINANT_TONE_FRACTION * left.len() as f64 * right.len() as f64).powi(2);
    let eps = 0.01 * max_mag;
    for (k, bin) in r_spec.iter_mut().enumerate() {
        if k < k_lo || k > k_hi {
            // A strong out-of-band tone can leak into many passband bins.
            // Check its squared cross-power before discarding the bin.
            if narrowband && l_spec[k].norm_sqr() * bin.norm_sqr() > max_bin_power {
                return Err(SyncError::Ambiguous);
            }
            bin.re = 0.0;
            bin.im = 0.0;
        } else {
            let mag = bin.re.hypot(bin.im);
            let denom = (mag + eps).powf(PHAT_BETA);
            bin.re /= denom;
            bin.im /= denom;
        }
    }

    let mut corr = ifft.make_output_vec();
    ifft.process(&mut r_spec, &mut corr)
        .map_err(|e| SyncError::FftError(e.to_string()))?;

    let min_ov = min_overlap.max(1).min(left.len().min(right.len())) as i64;
    let lag_min = -(left.len() as i64 - min_ov);
    let lag_max = right.len() as i64 - min_ov;
    let idx_for = |lag: i64| -> usize { lag.rem_euclid(fft_len as i64) as usize };

    let mut best_lag = 0_i64;
    let mut peak_val = f64::NEG_INFINITY;
    for lag in lag_min..=lag_max {
        let v = corr[idx_for(lag)];
        if v > peak_val {
            peak_val = v;
            best_lag = lag;
        }
    }
    if !peak_val.is_finite() || peak_val <= 0.0 {
        return Err(SyncError::Ambiguous);
    }

    // Parabolic sub-sample peak interpolation.
    let p_idx = idx_for(best_lag);
    let prev = corr[(p_idx + fft_len - 1) % fft_len];
    let next = corr[(p_idx + 1) % fft_len];
    let denom = prev - 2.0 * peak_val + next;
    let delta = if denom < -1e-15 {
        (0.5 * (prev - next) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    // Background statistics outside ±15 ms guard band.
    let guard = ((sr * 0.015).ceil() as u64).max(1);
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for lag in lag_min..=lag_max {
        if lag.abs_diff(best_lag) <= guard {
            continue;
        }
        let v = corr[idx_for(lag)];
        sum += v;
        sum_sq += v * v;
        count += 1;
    }
    if count < MIN_BACKGROUND_LAGS {
        return Err(SyncError::Ambiguous);
    }
    let mean = sum / count as f64;
    let var = (sum_sq / count as f64 - mean * mean).max(0.0);
    let psr = (peak_val - mean) / var.sqrt().max(1e-12);

    Ok(Peak {
        lag: best_lag,
        delta,
        psr,
        corr,
        lags: lag_min..=lag_max,
        guard,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng_audio(len: usize, mut seed: u32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as i16) as f32 / 32768.0
            })
            .collect()
    }

    #[test]
    fn gcc_phat_recovers_positive_negative_and_subsample_offsets() {
        let sr = 16_000_u32;
        let left = prng_audio(sr as usize * 3, 1);

        // Positive lag: right lags left by +0.25 s (4000 samples).
        let mut right_pos = vec![0.0_f32; 4000];
        right_pos.extend_from_slice(&left[..left.len() - 4000]);
        let res = estimate_audio_offset(&left, &right_pos, sr).unwrap();
        assert!((res.offset_secs - 0.25).abs() < 1e-3, "got {:?}", res);
        assert!(res.confidence >= MIN_PSR);

        // Negative lag: right leads left by -0.18 s (2880 samples).
        let mut right_neg = left[2880..].to_vec();
        right_neg.resize(left.len(), 0.0);
        let res = estimate_audio_offset(&left, &right_neg, sr).unwrap();
        assert!((res.offset_secs - (-0.18)).abs() < 1e-3, "got {:?}", res);
    }

    #[test]
    fn unrelated_periodic_and_constant_audio_are_rejected() {
        let sr = 16_000_u32;
        let left = prng_audio(sr as usize * 2, 7);
        assert!(matches!(
            estimate_audio_offset(&left, &prng_audio(sr as usize * 2, 99), sr),
            Err(SyncError::Ambiguous)
        ));
        let periodic: Vec<f32> = left[..400]
            .iter()
            .copied()
            .cycle()
            .take(left.len())
            .collect();
        assert!(matches!(
            estimate_audio_offset(&periodic, &periodic, sr),
            Err(SyncError::Ambiguous)
        ));
        // A strong 100 ms echo leaves a competing peak despite a high PSR.
        let mut echo = left.clone();
        for (sample, delayed) in echo[1600..].iter_mut().zip(&left) {
            *sample += 0.75 * delayed;
        }
        assert!(matches!(
            estimate_audio_offset(&left, &echo, sr),
            Err(SyncError::Ambiguous)
        ));
        let flat = vec![0.25_f32; 1024];
        assert!(matches!(
            estimate_audio_offset(&flat, &left[..1024], sr),
            Err(SyncError::NoSignal)
        ));

        // Periodic camera-frame-rate electrical comb (30 Hz harmonics + slight noise)
        // produces competing peaks every 1/30 s that must be rejected.
        let comb_len = sr as usize * 3;
        let comb_period = sr as usize / 30;
        let noise_l = prng_audio(comb_len, 11);
        let noise_r = prng_audio(comb_len, 22);
        let make_comb = |phase: usize, noise: &[f32]| -> Vec<f32> {
            (0..comb_len)
                .map(|i| {
                    let tick = if (i + phase) % comb_period < 4 {
                        1.0
                    } else {
                        0.0
                    };
                    tick + 0.05 * noise[i]
                })
                .collect()
        };
        assert!(matches!(
            estimate_audio_offset(&make_comb(0, &noise_l), &make_comb(137, &noise_r), sr),
            Err(SyncError::Ambiguous)
        ));
    }

    #[test]
    fn short_loop_with_multiple_reflections_has_no_unique_lag() {
        let left = prng_audio(5600, 13);
        let mut right = prng_audio(left.len(), 14);
        for (i, x) in right.iter_mut().enumerate() {
            let delayed = |lag| left[(i + left.len() - lag) % left.len()];
            *x += 0.12 * left[i] + 0.09 * delayed(512) + 0.09 * delayed(489);
        }
        right.rotate_right(3600);
        let result = estimate_audio_offset(&left.repeat(3), &right.repeat(3), 16_000);
        assert!(matches!(result, Err(SyncError::Ambiguous)), "{result:?}");
    }

    #[test]
    fn weak_waveform_correlation_preserves_a_split_window_drift_lock() {
        let left = prng_audio(96_000, 42);
        let mut right = prng_audio(left.len(), 1);
        for (i, x) in right.iter_mut().enumerate() {
            let t = i as f64 / (1.0 + 120e-6);
            let j = t as usize;
            *x = 3.0 * *x + left[j] + (left[j + 1] - left[j]) * t.fract() as f32;
        }
        right.rotate_right(3600);
        let result = estimate_audio_offset(&left, &right, 16_000).unwrap();
        assert!((result.offset_secs - 0.225).abs() < 0.001, "{result:?}");
    }

    #[test]
    fn weak_block_correlations_do_not_veto_a_fast_clock_drift_lock() {
        // A louder quarter second at the center of a 15 s probe anchors
        // the phase peak while -450 ppm smears the waveform elsewhere.
        let mut left = prng_audio(240_120, 45);
        for sample in &mut left[118_000..122_000] {
            *sample *= 1.7;
        }
        let right = (0..240_000)
            .map(|i| {
                let t = f64::from(i) / (1.0 - 450e-6);
                let j = t as usize;
                left[j] + (left[j + 1] - left[j]) * t.fract() as f32
            })
            .collect::<Vec<_>>();
        let left = &left[..right.len()];
        for (a, b, ppm) in [(left, &right[..], -450.0), (&right[..], left, 450.0)] {
            let result = estimate_audio_offset(a, b, 16_000).unwrap();
            assert!((result.offset_secs - ppm * 1e-6 * 7.5).abs() < 1.0 / 16_000.0);
        }
    }

    #[test]
    fn weak_sidelobes_inside_twenty_ms_do_not_establish_recurrence() {
        let left = prng_audio(96_000, 57);
        let mut right = prng_audio(left.len(), 58);
        let n = left.len();
        for (i, sample) in right.iter_mut().enumerate() {
            *sample += 0.06 * left[i] + 0.026 * (left[(i + 243) % n] + left[(i + n - 243) % n]);
        }
        let result = estimate_audio_offset(&left, &right, 16_000).unwrap();
        assert!(result.offset_secs.abs() < 1.0 / 16_000.0, "{result:?}");
    }

    #[test]
    fn clipped_whistle_with_a_32_ms_echo_keeps_the_direct_path() {
        // Clipping can move the whistle peak ahead of or behind the broadband match.
        for (seed, lag) in [(2, 35_602), (2, 35_584), (3, 35_628)] {
            let mut left = prng_audio(96_000, seed);
            let mut right = prng_audio(left.len(), seed + 1);
            for (i, sample) in right.iter_mut().enumerate() {
                *sample += 0.5 * left[(i + left.len() - lag) % left.len()];
            }
            for (signal, start) in [(&mut left, 3200), (&mut right, 38_806)] {
                for sample in signal.iter_mut() {
                    *sample *= 0.01;
                }
                for (i, sample) in signal[start..start + 1600].iter_mut().enumerate() {
                    let phase = std::f64::consts::TAU * 2800.0 * i as f64 / 16_000.0;
                    *sample += (0.28 * phase.sin()) as f32;
                }
            }
            for i in (512..right.len()).rev() {
                right[i] += 0.6 * right[i - 512];
            }
            for sample in &mut right {
                *sample = (8.0 * *sample).clamp(-1.0, 1.0);
            }
            let result = estimate_audio_offset(&left, &right, 16_000).unwrap();
            assert!(
                (result.offset_secs * 16_000.0 - 35_606.0).abs() < 16.0,
                "{result:?}"
            );
        }
    }

    #[test]
    fn clipped_whistle_with_weak_reflections_preserves_the_direct_path() {
        let mut left = prng_audio(96_000, 42);
        for (i, x) in left.iter_mut().enumerate() {
            *x *= 0.01;
            if (48_000..49_600).contains(&i) {
                *x += (0.28 * (std::f64::consts::TAU * 2800.0 * i as f64 / 16_000.0).sin()) as f32;
            }
        }
        let mut right = prng_audio(left.len(), 1);
        for (i, x) in right.iter_mut().enumerate() {
            let paths = left[(i + 512) % left.len()] + left[(i + left.len() - 512) % left.len()];
            *x = (8.0 * (0.15 * *x + left[i] + 0.7 * paths)).clamp(-1.0, 1.0);
        }
        right.rotate_right(3600);
        let result = estimate_audio_offset(&left, &right, 16_000).unwrap();
        assert!((result.offset_secs - 0.225).abs() < 0.001, "{result:?}");
    }

    #[test]
    fn independent_harmonics_and_out_of_band_tones_do_not_mask_broadband_audio() {
        for (left_hz, right_hz, gain) in [
            (50.0, 50.0, 0.01),
            (50.0, 50.0, 0.1),
            (6000.0, 6400.0, 0.1),
            (1500.0, 3000.0, 0.1),
        ] {
            let mut left = prng_audio(48_000, 32);
            let mut right = left.clone();
            right.rotate_right(3600);
            for (audio, hz, phase) in [(&mut left, left_hz, 0.0), (&mut right, right_hz, 1.2)] {
                for (i, sample) in audio.iter_mut().enumerate() {
                    let angle = std::f64::consts::TAU * hz * i as f64 / 16_000.0;
                    *sample = gain * *sample + (angle + phase).sin() as f32;
                }
            }
            let result = estimate_audio_offset(&left, &right, 16_000).unwrap();
            assert!((result.offset_secs - 0.225).abs() < 0.001, "{result:?}");
        }
    }

    #[test]
    fn loop_rejection_requires_the_same_period_in_both_channels() {
        let repeat = |period, seed| {
            prng_audio(period, seed)
                .into_iter()
                .map(f64::from)
                .cycle()
                .take(48_000)
                .collect::<Vec<_>>()
        };
        let shared = |period| {
            filter_and_check_loop(
                &mut repeat(5600, 31),
                &mut repeat(period, 32),
                16_000.0,
                1600,
            )
            .unwrap()
        };
        assert!(shared(5600));
        assert!(!shared(7200));
    }

    #[test]
    fn decorrelated_microphones_still_have_an_ambiguous_loop() {
        let left = prng_audio(16_000, 31);
        let mut echo = left.clone();
        echo.rotate_right(512);
        // The reflection can outrank both periodic peaks.
        for gain in [0.0, 0.55] {
            let mut right = prng_audio(16_000, 32);
            for i in 0..right.len() {
                right[i] += 0.18 * (left[i] + gain * echo[i]);
            }
            right.rotate_right(3600);
            let result = estimate_audio_offset(&left.repeat(3), &right.repeat(3), 16_000);
            assert!(matches!(result, Err(SyncError::Ambiguous)), "{result:?}");
        }
    }

    #[test]
    fn a_phase_inverted_burst_cannot_hide_a_repeated_clip() {
        let mut left = prng_audio(48_000, 71);
        let mut right = prng_audio(left.len(), 72);
        for i in 0..left.len() {
            right[i] += 0.3 * left[i];
            // Opposite polarity at high frequencies reverses the sign of
            // the whole-window correlation despite a clear passband peak.
            if i < 4800 {
                let burst = (std::f32::consts::TAU * 7000.0 * i as f32 / 16_000.0).sin();
                left[i] += 2.0 * burst;
                right[i] -= 2.0 * burst;
            }
        }
        right.rotate_right(3600);
        let result = estimate_audio_offset(&left.repeat(3), &right.repeat(3), 16_000);
        assert!(matches!(result, Err(SyncError::Ambiguous)), "{result:?}");
    }

    #[test]
    fn short_broadband_loop_and_periodic_clicks_have_no_unique_phase() {
        let mut click = vec![0.0; 16_000];
        click[8000] = 1.0;
        for (left, level, seeds) in [
            (prng_audio(16_000, 31).repeat(3), 0.02, 2..=2),
            (click.repeat(3), 0.02, 2..=2),
            (click.repeat(6), 0.05, 1..=24),
        ] {
            let mut right = left.clone();
            right.rotate_right(320);
            assert!(matches!(
                estimate_audio_offset(&left, &right, 16_000),
                Err(SyncError::Ambiguous)
            ));
            // Independent noise between clicks is not evidence of a unique delay.
            let noisy = |signal: &[f32], seed| {
                signal
                    .iter()
                    .zip(prng_audio(signal.len(), seed))
                    .map(|(s, noise)| s + level * noise)
                    .collect::<Vec<_>>()
            };
            for seed in seeds {
                let result =
                    estimate_audio_offset(&noisy(&left, seed), &noisy(&right, seed + 1), 16_000);
                assert!(
                    matches!(result, Err(SyncError::Ambiguous)),
                    "seed {seed}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn periodic_impulses_at_block_boundaries_cannot_establish_a_lock() {
        let mut left = prng_audio(96_000, 1);
        let mut right = prng_audio(left.len(), 2);
        for (i, sample) in right.iter_mut().enumerate() {
            *sample += 0.25 * left[(i + left.len() - 35_600) % left.len()];
        }
        for i in (1600..left.len()).step_by(3200) {
            left[i] += 50.0;
            right[i + 397] += 50.0;
        }
        let result = estimate_audio_offset(&left, &right, 16_000);
        assert!(matches!(result, Err(SyncError::Ambiguous)), "{result:?}");
    }

    #[test]
    fn periodic_impulses_must_beat_both_adjacent_alignments() {
        // A weak shared path can make both block comparisons favor the
        // false 397-sample lock, leaving the splits to establish recurrence.
        // Jitter can move the strongest sidelobe to twice the period or
        // spread the evidence across both pairs of sidelobes.
        for (seconds, seed, period, phases, jitter, shared, amplitude, width) in [
            (6, 210, 3360, [1, 1], None, 0.0, 50.0, 1),
            (6, 95, 3760, [1600, 1997], None, 0.0, 50.0, 1),
            (6, 95, 3760, [1600, 1997], Some((10, 1)), 0.0, 50.0, 1),
            (6, 8, 3760, [1600, 1997], Some((10, 2)), 0.1, 50.0, 1),
            (6, 8, 8000, [1600, 1997], Some((10, 1)), 0.1, 50.0, 1),
            (6, 5, 3760, [1600, 1997], Some((23, 1)), 0.1, 50.0, 1),
            (6, 7, 3760, [1600, 1997], Some((23, 1)), 0.1, 125.0, 1),
            // The false lag has some waveform support even after removing
            // the clicks. The independent broadband peak is at 35,600.
            (6, 1, 16_000, [800, 1197], Some((4, 2)), 0.065, 150.0, 1),
            (6, 1, 16_000, [800, 1197], Some((4, 2)), 0.065, 150.0, 2),
            (6, 1, 16_000, [800, 1197], Some((4, 2)), 0.065, 150.0, 8),
            (6, 1, 16_000, [320, 717], Some((4, 2)), 0.065, 150.0, 1),
            (6, 1, 16_000, [8000, 8397], Some((4, 2)), 0.065, 150.0, 1),
            (5, 2, 32_000, [11_200, 11_597], None, 0.065, 150.0, 1),
            (5, 2, 32_000, [800, 1197], None, 0.065, 150.0, 1),
            (5, 2, 32_000, [8000, 8397], None, 0.065, 150.0, 1),
            // Only the second harmonic survives full-window peak selection.
            (6, 3, 16_000, [1600, 1997], Some((4, 2)), 0.0, 100.0, 1),
            // Three clicks in five seconds leave one in the second half.
            (5, 3, 32_000, [320, 717], None, 0.0, 200.0, 1),
        ] {
            let mut left = prng_audio(seconds * 16_000, seed);
            let mut right = prng_audio(left.len(), seed + 1);
            for (i, sample) in right.iter_mut().enumerate() {
                *sample += shared * left[(i + left.len() - 397) % left.len()]
                    + 0.25 * left[(i + left.len() - 35_600) % left.len()];
            }
            for (signal, phase) in [&mut left, &mut right].into_iter().zip(phases) {
                let mut background = 0.0;
                for sample in signal.iter_mut() {
                    background = 0.98 * background + *sample;
                    *sample = background;
                }
                for (k, i) in (phase..signal.len()).step_by(period).enumerate() {
                    let delay = jitter
                        .filter(|&(index, _)| k == index)
                        .map_or(0, |(_, delay)| delay);
                    let start = i + delay;
                    for sample in &mut signal[start..start + width] {
                        *sample += amplitude;
                    }
                }
            }
            let result = estimate_audio_offset(&left, &right, 16_000);
            assert!(
                matches!(result, Err(SyncError::Ambiguous)),
                "{period}, jitter {jitter:?}, width {width}: {result:?}"
            );
        }
    }

    #[test]
    fn shared_in_band_tone_preserves_broadband_clock_drift() {
        let signal = prng_audio(96_000, 42);
        let probes = [30.0, 260.0, 490.0].map(|time_secs| {
            let mut left = signal.clone();
            let mut right = signal.clone();
            let delay = (120e-6 * time_secs * 16_000.0_f64).round() as usize;
            right.rotate_right(delay);
            for (samples, phase) in [(&mut left, 0.0), (&mut right, 1.2)] {
                for (i, sample) in samples.iter_mut().enumerate() {
                    let angle = std::f64::consts::TAU * 1500.0 * i as f64 / 16_000.0;
                    *sample += (angle + phase).sin() as f32;
                }
            }
            let res = estimate_audio_offset(&left, &right, 16_000).unwrap();
            DriftProbe {
                time_secs,
                offset_secs: res.offset_secs,
                confidence: res.confidence,
            }
        });
        let est = fit_clock_drift(&probes).unwrap();
        assert!((est.drift_ppm - 120.0).abs() < 1.0, "{est:?}");
    }

    #[test]
    fn interference_cannot_favor_a_reflection_over_the_direct_path() {
        for (left_hz, right_hz, gain) in [(50.0, 50.0, 50.0), (1500.0, 3000.0, 2.0)] {
            let mut left = prng_audio(48_000, 42);
            let mut right = left.clone();
            for (sample, delayed) in right[512..].iter_mut().zip(&left) {
                *sample += 0.6 * delayed;
            }
            // At this delay the 50 Hz hum aligns better with the reflection.
            right.rotate_right(3890);
            for (signal, hz, phase) in [(&mut left, left_hz, 0.0), (&mut right, right_hz, 1.2)] {
                for (i, x) in signal.iter_mut().enumerate() {
                    let angle = std::f64::consts::TAU * hz * i as f64 / 16_000.0 + phase;
                    *x += gain * angle.sin() as f32;
                }
            }
            let res = estimate_audio_offset(&left, &right, 16_000).unwrap();
            assert!(
                (res.offset_secs - 3890.0 / 16_000.0).abs() < 0.001,
                "{res:?}"
            );
        }
    }

    fn filtered_noise(seconds: usize) -> Vec<f32> {
        let mut audio = prng_audio(seconds * 16_000, 19);
        let mut background = 0.0;
        for sample in &mut audio {
            background = 0.95 * background + 0.03 * *sample;
            *sample = background;
        }
        audio
    }

    #[test]
    fn repeated_clipped_whistles_cannot_override_a_stronger_broadband_match() {
        // With a preceding whistle on the right, the broadband match is
        // the mirror of the strongest competing peak.
        // Longer whistles put several close sidelobes ahead of the true period.
        for (len, right_start, duration) in [
            (160_000, 38_806, 1600),
            (96_000, 6806, 1600),
            (96_000, 6806, 2400),
        ] {
            let mut left = prng_audio(len, 2);
            let mut right = prng_audio(left.len(), 3);
            for (i, sample) in right.iter_mut().enumerate() {
                *sample += 0.25 * left[(i + left.len() - 35_606) % left.len()];
            }
            for (signal, start, gain) in [(&mut left, 3200, 1.0), (&mut right, right_start, 8.0)] {
                for (i, sample) in signal.iter_mut().enumerate() {
                    *sample *= 0.006;
                    if i >= start && (i - start) % 32_000 < duration {
                        let phase = std::f64::consts::TAU * 2800.0 * (i - start) as f64 / 16_000.0;
                        *sample += (0.28 * phase.sin()) as f32;
                    }
                    *sample = (*sample * gain).clamp(-1.0, 1.0);
                }
            }
            let result = estimate_audio_offset(&left, &right, 16_000);
            assert!(matches!(result, Err(SyncError::Ambiguous)), "{result:?}");
        }
    }

    #[test]
    fn whistles_on_clipped_audio_do_not_mask_a_unique_match() {
        for (level, delay) in [(1.0, 3200), (0.33, 3600), (0.16, 3600)] {
            let mut left = filtered_noise(4);
            for (i, sample) in left.iter_mut().enumerate() {
                *sample *= level;
                if i % 32_000 < 1600 {
                    *sample += 0.4 * (std::f32::consts::TAU * 2800.0 * i as f32 / 16_000.0).sin();
                }
            }
            let mut right: Vec<_> = left.iter().map(|s| (s * 8.0).clamp(-1.0, 1.0)).collect();
            right.rotate_right(delay);
            let res = estimate_audio_offset(&left, &right, 16_000).unwrap();
            assert!(
                (res.offset_secs - delay as f64 / 16_000.0).abs() < 0.001,
                "{res:?}"
            );
        }
    }

    #[test]
    fn decorrelated_microphones_preserve_a_weaker_reflection() {
        let mut left = prng_audio(48_000, 71);
        let mut right = prng_audio(left.len(), 72);
        for (i, sample) in right.iter_mut().enumerate() {
            // A short shared burst dominates the whole-window correlation.
            *sample += 0.4 * left[i];
            if (16_000..19_200).contains(&i) {
                let tone = 4.0 * (std::f32::consts::TAU * 1000.0 * i as f32 / 16_000.0).sin();
                *sample += tone;
                left[i] += tone;
            }
        }
        for i in (512..right.len()).rev() {
            right[i] += 0.6 * right[i - 512];
        }
        right.rotate_right(3600);
        let res = estimate_audio_offset(&left, &right, 16_000).unwrap();
        assert!((res.offset_secs - 0.225).abs() < 0.001, "{res:?}");
    }

    #[test]
    fn a_loud_transient_does_not_turn_a_wall_reflection_into_a_second_match() {
        let mut left = filtered_noise(3);
        // A short tone has the same phase on both paths 32 ms apart.
        for (i, sample) in left[16_000..19_200].iter_mut().enumerate() {
            *sample += 0.2 * (std::f32::consts::TAU * 1000.0 * i as f32 / 16_000.0).sin();
        }
        let mut right = left.clone();
        for (sample, delayed) in right[512..].iter_mut().zip(&left) {
            *sample += 0.6 * delayed;
        }
        let res = estimate_audio_offset(&left, &right, 16_000).unwrap();
        assert!(res.offset_secs.abs() < 0.001, "{res:?}");
    }

    #[test]
    fn indoor_reflections_preserve_direct_path_and_clock_drift() {
        let sr = 16_000;
        // A loud whistle on clipped broadband audio reduces the whitening of echoes.
        let mut left = prng_audio(sr * 4, 17);
        for (i, sample) in left.iter_mut().enumerate() {
            let whistle = (std::f32::consts::TAU * 2400.0 * i as f32 / sr as f32).sin();
            if i % sr < sr / 8 {
                *sample += 0.9 * whistle;
            }
            *sample = sample.clamp(-0.7, 0.7);
        }
        for (delay, gain) in [(512, 0.6), (1600, 0.35), (1600, 0.6)] {
            let probes = [30.0, 1200.0, 2272.5].map(|time_secs| {
                let shift = ((1.0 + 120e-6 * time_secs) * sr as f64).round() as usize;
                let mut right = vec![0.0; left.len()];
                for (i, &sample) in left[shift..].iter().enumerate() {
                    right[i] += sample;
                    right[i + delay] += gain * sample;
                }
                let res = estimate_audio_offset(&left, &right, sr as u32).unwrap();
                DriftProbe {
                    time_secs,
                    offset_secs: res.offset_secs,
                    confidence: res.confidence,
                }
            });
            let est = fit_clock_drift(&probes).unwrap();
            assert!((est.offset_0_secs + 1.0).abs() < 0.001, "{est:?}");
            assert!((est.drift_ppm + 120.0).abs() < 1.0, "{est:?}");
        }
    }

    #[test]
    fn only_a_displaced_start_needs_an_early_cross_check() {
        let probe = |time_secs| DriftProbe {
            time_secs,
            offset_secs: 1.0 + time_secs * 40e-6,
            confidence: 20.0,
        };
        for endpoint in [0, 2] {
            for error in [0.060, 0.120] {
                let mut probes = [30.0, 1155.5, 2272.5, 1714.0].map(probe);
                probes[endpoint].offset_secs += error;
                let fit = fit_clock_drift(&probes[..3]);
                assert!(matches!(fit, Err(SyncError::Ambiguous)), "{fit:?}");
                if endpoint == 0 {
                    assert!(matches!(
                        fit_clock_drift(&probes),
                        Err(SyncError::UnconfirmedStart(_))
                    ));
                    continue;
                }
                let est = fit_clock_drift(&probes).unwrap();
                assert!((est.offset_0_secs - 1.0).abs() < 1e-6, "{est:?}");
                assert!((est.drift_ppm - 40.0).abs() < 1e-6, "{est:?}");
            }
        }
    }

    #[test]
    fn short_baselines_do_not_turn_packet_jitter_into_drift() {
        let probe = |time_secs, offset_secs| DriftProbe {
            time_secs,
            offset_secs,
            confidence: 20.0,
        };
        let start = probe(30.0, 0.0);
        for probes in [
            &[start, probe(58.5, 0.0), probe(78.5, 0.020)][..],
            &[start, probe(90.5, 0.020)],
        ] {
            let est = fit_clock_drift(probes).unwrap();
            assert_eq!(est.drift_ppm, 0.0, "{est:?}");
            assert!((0.0..=0.020).contains(&est.offset_0_secs));
        }
    }

    #[test]
    fn competing_short_slopes_do_not_confirm_a_constant_clock() {
        // Either inner probe can be dropped to corroborate a slope over 180 ppm.
        let probes = [(0.0, 0.0), (60.0, 0.009), (90.0, 0.0188), (120.0, 0.0225)].map(
            |(time_secs, offset_secs)| DriftProbe {
                time_secs,
                offset_secs,
                confidence: 20.0,
            },
        );
        let result = fit_clock_drift(&probes);
        assert!(matches!(result, Err(SyncError::Ambiguous)), "{result:?}");
    }

    #[test]
    fn short_recordings_need_independent_evidence_for_a_constant_subset() {
        let probe = |(time_secs, offset_secs)| DriftProbe {
            time_secs,
            offset_secs,
            confidence: 20.0,
        };
        // A 104 s recording leaves only 59.5 s between probe centers.
        let short = [(28.894, 2.211934), (88.407, 2.186599), (62.402, 2.196565)].map(probe);
        // At 108 s the last 28 s interval differs from the fit by 112 ppm.
        let noisy = [
            (28.89403, 2.21193427),
            (92.40931, 2.18138100),
            (64.40105, 2.19789900),
        ]
        .map(probe);
        // At 140 s, dropping the start leaves a short, apparently constant tail.
        let longer = [
            (28.894, 2.211934),
            (122.414, 2.172054),
            (79.407, 2.185382),
            (101.409, 2.181416),
        ]
        .map(probe);
        for (probes, ppm) in [
            (&short[..], -427.26),
            (&noisy[..], -477.28),
            (&longer[..], -424.99),
        ] {
            let est = fit_clock_drift(probes).unwrap();
            assert_eq!(est.offset_frames_rounded(30_000.0 / 1001.0), 67);
            assert!((est.drift_ppm - ppm).abs() < 0.1, "{est:?}");
        }

        // A packet step that isolates the start needs an early check.
        // A step in the last window still leaves three stationary probes.
        let mut stationary = [
            (29.0, 2.245),
            (165.4, 2.225),
            (100.4, 2.225),
            (133.4, 2.225),
        ]
        .map(probe);
        assert!(matches!(
            fit_clock_drift(&stationary),
            Err(SyncError::UnconfirmedStart(tail)) if tail.drift_ppm == 0.0
        ));
        stationary[0].offset_secs = 2.225;
        stationary[1].offset_secs = 2.245;
        assert_eq!(fit_clock_drift(&stationary).unwrap().drift_ppm, 0.0);

        // At -260 ppm a displaced midpoint leaves no consistent triple.
        let displaced = [
            (28.887, 2.225412),
            (165.407, 2.186961),
            (100.390, 2.220045),
            (133.400, 2.200420),
        ]
        .map(probe);
        let result = fit_clock_drift(&displaced);
        assert!(matches!(result, Err(SyncError::Ambiguous)), "{result:?}");
    }

    #[test]
    fn directional_short_intervals_survive_timing_jitter() {
        // Measured (probe center, offset) pairs from 108 s at +425 ppm
        // and 106 s at -380 and +400 ppm. All predictions miss by <8 ms.
        for (samples, expected) in [
            (
                [
                    (28.88150, 2.23700235),
                    (92.36630, 2.26740209),
                    (64.37472, 2.25055646),
                ],
                474.60,
            ),
            (
                [
                    (28.89302, 2.21396695),
                    (90.40710, 2.18579017),
                    (63.39937, 2.20126404),
                ],
                -453.98,
            ),
            (
                [
                    (28.88186, 2.23627057),
                    (90.36753, 2.26493659),
                    (63.37551, 2.24897830),
                ],
                461.78,
            ),
        ] {
            let probes = samples.map(|(time_secs, offset_secs)| DriftProbe {
                time_secs,
                offset_secs,
                confidence: 20.0,
            });
            let est = fit_clock_drift(&probes).unwrap();
            assert_eq!(est.offset_frames_rounded(30_000.0 / 1001.0), 67);
            assert!((est.drift_ppm - expected).abs() < 0.1, "{est:?}");
        }
    }

    #[test]
    fn stationary_fit_excludes_the_displaced_endpoint() {
        // A 20 ms endpoint advance moves the four-probe mean across a frame boundary.
        let probes = [
            (28.889, 2.22288245, 20.0),
            (122.398, 2.20343309, 10.0),
            (79.388, 2.22321721, 22.0),
            (101.388, 2.22336615, 21.0),
        ]
        .map(|(time_secs, offset_secs, confidence)| DriftProbe {
            time_secs,
            offset_secs,
            confidence,
        });
        let est = fit_clock_drift(&probes).unwrap();
        assert_eq!(est.offset_frames_rounded(30_000.0 / 1001.0), 67);
        assert!((est.offset_0_secs - 2.22315527).abs() < 1e-8);
        assert_eq!(est.drift_ppm, 0.0);
        assert_eq!(est.confidence, 20.0);
    }

    #[test]
    fn slow_drift_survives_a_displaced_endpoint() {
        // 220 s at -97 ppm, with a 10 ms advance over seconds 191..212.
        let probes = [
            (28.88860, 2.22280936),
            (198.40211, 2.19578727),
            (117.39295, 2.21409815),
            (158.39478, 2.21043097),
        ]
        .map(|(time_secs, offset_secs)| DriftProbe {
            time_secs,
            offset_secs,
            confidence: 20.0,
        });
        let est = fit_clock_drift(&probes).unwrap();
        assert_eq!(est.offset_frames_rounded(30_000.0 / 1001.0), 67);
        assert!((est.drift_ppm + 96.04).abs() < 0.01, "{est:?}");
    }

    #[test]
    fn stationary_tail_must_confirm_the_initial_offset() {
        // 185 s at -145 ppm, with the midpoint advanced by 128 samples.
        let probes = [
            (28.89006, 2.21988466),
            (165.39766, 2.20480173),
            (100.39830, 2.20339013),
            (133.39703, 2.20593945),
        ]
        .map(|(time_secs, offset_secs)| DriftProbe {
            time_secs,
            offset_secs,
            confidence: 20.0,
        });
        let result = fit_clock_drift(&probes);
        assert!(
            matches!(result, Err(SyncError::UnconfirmedStart(_))),
            "{result:?}"
        );
    }

    #[test]
    fn unresolved_midpoint_displacement_cannot_confirm_zero_drift() {
        // Measured offsets on 185 s clips with a 12 ms delay over seconds 89..110.
        for (ppm, offsets) in [
            (-115, [2.21925967, 2.20561547, 2.22500558, 2.21054083]),
            (-130, [2.22111208, 2.20141170, 2.22349232, 2.20851665]),
            (-140, [2.22003895, 2.20563725, 2.22225059, 2.20661133]),
        ] {
            let probes: [_; 4] = std::array::from_fn(|i| DriftProbe {
                time_secs: [28.89, 165.40, 100.39, 133.40][i],
                offset_secs: offsets[i],
                confidence: 20.0,
            });
            let result = fit_clock_drift(&probes);
            assert!(
                matches!(result, Err(SyncError::Ambiguous)),
                "{ppm}: {result:?}"
            );
        }
    }

    #[test]
    fn a_reversal_cannot_confirm_a_consequential_constant_offset() {
        let probes = [(29.0, 0.0), (90.5, 0.012), (63.5, 0.020)].map(|(time_secs, offset_secs)| {
            DriftProbe {
                time_secs,
                offset_secs,
                confidence: 20.0,
            }
        });
        let result = fit_clock_drift(&probes);
        assert!(matches!(result, Err(SyncError::Ambiguous)), "{result:?}");
    }

    #[test]
    fn one_packet_step_does_not_corroborate_short_baseline_drift() {
        // The first 53 s of a 104 s recording are delayed by one packet.
        // The midpoint and late probes both fall after the step.
        for (start, middle, end) in [(0.020, 0.0, 0.0), (0.0, 0.002, 0.020)] {
            let probes =
                [(29.99, start), (90.5, end), (63.5, middle)].map(|(time_secs, offset_secs)| {
                    DriftProbe {
                        time_secs,
                        offset_secs,
                        confidence: 20.0,
                    }
                });
            let est = fit_clock_drift(&probes).unwrap();
            assert_eq!(est.drift_ppm, 0.0, "{est:?}");
        }
    }

    #[test]
    fn displaced_midpoint_does_not_flatten_a_short_clock_fit() {
        // 185 s clip with 64 samples of padding and a 12 ms delay from 89 to 110 s.
        let probes = [29.0, 165.5, 100.5, 133.5].map(|time_secs| DriftProbe {
            time_secs,
            offset_secs: 2.225
                + 64.0 / 16_000.0
                + 200e-6 * time_secs
                + if (89.0..110.0).contains(&time_secs) {
                    0.012
                } else {
                    0.0
                },
            confidence: 20.0,
        });
        let est = fit_clock_drift(&probes).unwrap();
        assert!((est.drift_ppm - 200.0).abs() < 1e-6, "{est:?}");
        assert_eq!(est.offset_frames_rounded(30_000.0 / 1001.0), 67);
    }

    #[test]
    fn corroborated_short_baseline_retains_clock_drift() {
        for ppm in [-501.0, -500.0, -120.0, 350.0, 500.0, 501.0] {
            for baseline in [60.0, 161.0] {
                let probes = [0.0, 0.5, 1.0].map(|fraction| {
                    let time_secs = 30.0 + fraction * baseline;
                    DriftProbe {
                        time_secs,
                        offset_secs: -1.0 + time_secs * ppm * 1e-6,
                        confidence: 20.0,
                    }
                });
                let fit = fit_clock_drift(&probes);
                if ppm.abs() > 500.0 {
                    assert!(matches!(fit, Err(SyncError::Ambiguous)), "{fit:?}");
                } else {
                    let est = fit.unwrap();
                    assert!((est.drift_ppm - ppm).abs() < 1e-6, "{est:?}");
                }
            }
        }
    }

    #[test]
    fn low_frequency_rumble_preserves_a_broadband_match_across_fft_sizes() {
        let mut audio = prng_audio(36_000, 32);
        for (i, sample) in audio.iter_mut().enumerate() {
            *sample += (std::f32::consts::TAU * 40.0 * i as f32 / 16_000.0).sin();
        }
        for len in [32_000, 36_000] {
            let res = estimate_audio_offset(&audio[..len], &audio[..len], 16_000).unwrap();
            assert!(res.offset_secs.abs() < 0.001, "{res:?}");
        }
    }

    #[test]
    fn quantized_tones_below_the_passband_have_no_unique_offset() {
        for (hz, amplitude) in [
            (49.9, 100.0),
            (50.0, 20_000.0),
            (120.0, 20_000.0),
            (280.0, 20_000.0),
            (290.0, 20_000.0),
            (295.0, 20_000.0),
        ] {
            let tone: Vec<_> = (0..19_200)
                .map(|i| {
                    let phase = std::f64::consts::TAU * hz * f64::from(i) / 16_000.0;
                    (amplitude * phase.sin()).round() as f32 / 32768.0
                })
                .collect();
            for ms in [500, 600, 750, 1000, 1200] {
                let signal = &tone[..ms * 16];
                let result = estimate_audio_offset(signal, signal, 16_000);
                assert!(
                    matches!(result, Err(SyncError::Ambiguous)),
                    "{hz} Hz for {ms} ms: {result:?}"
                );
            }
        }
    }

    #[test]
    fn short_overlap_cannot_establish_a_lock() {
        let left = prng_audio(400, 82);
        let right = prng_audio(400, 83);
        assert!(matches!(
            estimate_audio_offset(&left, &right, 16_000),
            Err(SyncError::Ambiguous)
        ));

        // Only the two lags at ±241 lie outside the 240-sample guard band.
        let signal: Vec<_> = prng_audio(482, 42).into_iter().map(f64::from).collect();
        assert!(matches!(
            gcc_phat_peak(&signal, &signal, 16_000.0, 241, 1.0),
            Err(SyncError::Ambiguous)
        ));

        // Even a perfect match must leave two quarter-second halves to verify.
        let audio = prng_audio(8_001, 42);
        assert!(matches!(
            estimate_audio_offset(&audio[1..], &audio[..8_000], 16_000),
            Err(SyncError::Ambiguous)
        ));
        estimate_audio_offset(&audio[..8_000], &audio[..8_000], 16_000).unwrap();
    }

    #[test]
    fn high_confidence_midpoint_needs_independent_confirmation() {
        let probe = |time_secs, offset_secs, confidence| DriftProbe {
            time_secs,
            offset_secs,
            confidence,
        };
        let start = probe(0.0, 0.0, 20.0);
        let end = probe(3600.0, 0.0, 10.0);
        let displaced = probe(1800.0, 0.5, 30.0);
        assert!(matches!(
            fit_clock_drift(&[start, end, displaced]),
            Err(SyncError::Ambiguous)
        ));

        let extra = probe(2700.0, 0.0, 15.0);
        let est = fit_clock_drift(&[start, end, displaced, extra]).unwrap();
        assert_eq!(est.offset_0_secs, 0.0);
        assert_eq!(est.drift_ppm, 0.0);
        assert!(matches!(
            fit_clock_drift(&[start, end, displaced, probe(2700.0, -0.5, 40.0)]),
            Err(SyncError::Ambiguous)
        ));
    }

    #[test]
    fn clock_drift_fit_recovers_offset_and_ppm_and_rejects_outlier() {
        // True offset(t) = 0.400 + 25e-6 * t (25 ppm crystal drift).
        let p1 = DriftProbe {
            time_secs: 200.0,
            offset_secs: 0.405,
            confidence: 40.0,
        };
        let p2 = DriftProbe {
            time_secs: 1000.0,
            offset_secs: 0.425,
            confidence: 45.0,
        };
        let est = fit_clock_drift(&[p1, p2]).unwrap();
        assert!((est.offset_0_secs - 0.400).abs() < 1e-6);
        assert!((est.drift_ppm - 25.0).abs() < 1e-3);

        // Discarding an outlier must leave enough probes to verify the slope.
        let outlier = DriftProbe {
            time_secs: 600.0,
            offset_secs: 3.9,
            confidence: 12.0,
        };
        assert!(matches!(
            fit_clock_drift(&[p1, outlier, p2]),
            Err(SyncError::Ambiguous)
        ));
        let extra = DriftProbe {
            time_secs: 800.0,
            offset_secs: 0.420,
            confidence: 30.0,
        };
        let est3 = fit_clock_drift(&[p1, outlier, p2, extra]).unwrap();
        assert!((est3.offset_0_secs - 0.400).abs() < 1e-6);
        assert!((est3.drift_ppm - 25.0).abs() < 1e-3);

        // Short-baseline probes within seek-jitter floor average cleanly with zero drift.
        let s1 = DriftProbe {
            time_secs: 15.0,
            offset_secs: 0.500,
            confidence: 40.0,
        };
        let s2 = DriftProbe {
            time_secs: 35.0,
            offset_secs: 0.512,
            confidence: 45.0,
        };
        let est_short = fit_clock_drift(&[s1, s2]).unwrap();
        assert!((est_short.offset_0_secs - 0.506).abs() < 1e-6);
        assert_eq!(est_short.drift_ppm, 0.0);

        // Even identical measurements cannot corroborate their own timestamp.
        assert!(matches!(
            fit_clock_drift(&[p1, p2, extra, extra]),
            Err(SyncError::Ambiguous)
        ));

        // Conflicting equal-time probes are rejected.
        let bad_same = DriftProbe {
            time_secs: 15.0,
            offset_secs: 1.500,
            confidence: 40.0,
        };
        assert!(matches!(
            fit_clock_drift(&[s1, bad_same]),
            Err(SyncError::Ambiguous)
        ));
    }

    #[test]
    fn audio_sync_has_no_one_second_discontinuity() {
        let sr = 16_000_u32;
        for len in [15_000_usize, 16_000, 16_100, 18_000] {
            let sig = prng_audio(len, 42);
            let res = estimate_audio_offset(&sig, &sig, sr)
                .unwrap_or_else(|e| panic!("length {len} failed: {e}"));
            assert!(
                res.offset_secs.abs() < 1e-3,
                "length {len} offset={}",
                res.offset_secs
            );
            assert!(res.confidence >= MIN_PSR);

            // Also verify a nonzero shift (+0.125s = 2000 samples) across the 1.0s boundary.
            let shift = 2000usize;
            let mut shifted = vec![0.0_f32; shift];
            shifted.extend_from_slice(&sig[..len - shift]);
            let res_shift = estimate_audio_offset(&sig, &shifted, sr)
                .unwrap_or_else(|e| panic!("shifted length {len} failed: {e}"));
            assert!(
                (res_shift.offset_secs - 0.125).abs() < 1e-3,
                "shifted length {len} offset={}",
                res_shift.offset_secs
            );
        }
    }

    #[test]
    fn aligned_offset_and_frame_sync_match_linear_clock_for_all_sign_combos() {
        let fps = 30.0;
        for (offset_0_secs, drift_ppm) in [
            (10.0, 500.0),
            (10.0, -500.0),
            (-1000.5, 500.0),
            (-999.5, -500.0),
            (0.0, -37.7),
            (0.49 / fps, 37.7),
            (-0.49 / fps, -37.7),
        ] {
            let est = ClockSyncEstimate {
                offset_0_secs,
                drift_ppm,
                confidence: 40.0,
            };
            let offset_us = est.aligned_offset_us();
            let sync = reco_core::calibration::FrameSync::new(offset_us, est.drift_ppm).unwrap();
            let schedule =
                reco_core::calibration::PairingSchedule::new(&[(30, 1), (30, 1)], sync).unwrap();
            let d = drift_ppm * 1e-6;
            let l0 = schedule.camera_frame(0, 0).unwrap();
            let r0 = schedule.camera_frame(1, 0).unwrap();
            let true_r0 = ((1.0 + d) * (l0 as f64 / fps) + offset_0_secs) * fps;
            let initial_phase_err = (r0 as f64 - true_r0).abs();
            assert!(initial_phase_err <= 0.5 + 1e-3);
            for n in [0_u64, 300, 13_000, 15_000, 45_000, 81_000] {
                let l = schedule.camera_frame(0, n).unwrap();
                let r = schedule.camera_frame(1, n).unwrap();
                let ideal_from_offset =
                    sync.camera_time_secs(2, 1, 0.0) * fps + (n as f64) * (1.0 + d);
                assert!(
                    (r as f64 - ideal_from_offset).abs() <= 0.5 + 1e-6,
                    "offset_0={offset_0_secs}, drift={drift_ppm}, n={n}: r={r} vs quantized ideal={ideal_from_offset}"
                );
                let true_r = ((1.0 + d) * (l as f64 / fps) + offset_0_secs) * fps;
                assert!(
                    (r as f64 - true_r).abs() <= 0.5 + initial_phase_err + 1e-3,
                    "offset_0={offset_0_secs}, drift={drift_ppm}, n={n}: r={r} vs true_r={true_r}"
                );
            }
        }
    }

    #[test]
    fn fit_clock_drift_and_fit_probes_reject_non_finite_probes_and_overflow() {
        let valid = DriftProbe {
            time_secs: 0.0,
            offset_secs: 0.1,
            confidence: 20.0,
        };
        let bad_probes = [
            DriftProbe {
                time_secs: f64::NAN,
                offset_secs: 0.1,
                confidence: 20.0,
            },
            DriftProbe {
                time_secs: 200.0,
                offset_secs: f64::NAN,
                confidence: 20.0,
            },
            DriftProbe {
                time_secs: 200.0,
                offset_secs: 0.1,
                confidence: f64::NAN,
            },
            DriftProbe {
                time_secs: f64::INFINITY,
                offset_secs: 0.1,
                confidence: 20.0,
            },
            DriftProbe {
                time_secs: 200.0,
                offset_secs: f64::NEG_INFINITY,
                confidence: 20.0,
            },
        ];

        for bad in bad_probes {
            assert!(matches!(
                fit_probes(&[valid, bad], false, JITTER_SECS),
                Err(SyncError::Ambiguous)
            ));
            assert!(matches!(
                fit_clock_drift(&[valid, bad]),
                Err(SyncError::Ambiguous)
            ));
        }

        // Finite extreme timestamps where `dt * dt` overflows to `+Inf` (`slope = Inf/Inf = NaN`).
        let huge = DriftProbe {
            time_secs: 1e308,
            offset_secs: 0.1,
            confidence: 20.0,
        };
        assert!(matches!(
            fit_probes(&[valid, huge], true, JITTER_SECS),
            Err(SyncError::Ambiguous)
        ));
        assert!(matches!(
            fit_clock_drift(&[valid, huge]),
            Err(SyncError::Ambiguous)
        ));

        // Identical timestamps with `require_slope = true` (`0.0 / 0.0 = NaN`).
        assert!(matches!(
            fit_probes(&[valid, valid], true, JITTER_SECS),
            Err(SyncError::Ambiguous)
        ));
    }
}
