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
/// A near tie outside the ±15 ms guard band needs independent confirmation.
const MAX_COMPETING_RATIO: f64 = 0.65;
/// Ignore weak sidelobes even when a loud whistle dominates the PCM energy.
const MIN_COMPETING_RATIO: f64 = 0.2;
/// Below this support, phase drift makes waveform ratios unreliable.
const MIN_BLOCK_CORRELATION: f64 = 0.1;
/// Strong sustained echoes can compete even after whitening reduces their peak.
const MIN_SECONDARY_CORRELATION: f64 = 0.5;
/// A loop repeats across blocks in both microphones, even with different polarity.
const MIN_REPEAT_CORRELATION: f64 = 0.7;
const MAX_SECONDARY_RATIO: f64 = 0.7;
/// Ignore passband leakage more than 40 dB below the normalized input power.
const MIN_BAND_POWER_RATIO: f64 = 1e-4;
/// Reject a cross-spectrum concentrated in only a few bins before whitening.
const MIN_EFFECTIVE_BINS: f64 = 6.0;
/// Demand a wider spectrum when a dominant tone can leak across the band edge.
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
    /// Round the temporal offset at aligned frame 0 to the nearest video frame.
    ///
    /// The probe model `offset(t_L) = offset_0 + d * t_L` is anchored at left
    /// time `t_L = 0`:
    /// - When `offset_0_secs >= 0`, aligned frame 0 is `(t_L = 0, t_R = offset_0)`,
    ///   so camera 1 skips `round(offset_0_secs * fps)` leading frames.
    /// - When `offset_0_secs < 0`, aligned frame 0 is `(t_L = -offset_0 / (1 + d), t_R = 0)`,
    ///   so camera 0 skips `round((-offset_0_secs / (1 + d)) * fps)` leading frames.
    ///
    /// Paired with [`reco_core::calibration::FrameSync`], drift slip tracks the
    /// quantized `sync_offset` slope within ±0.5 frames for all `n >= 0`, keeping
    /// total error against the continuous audio model bounded by `<= 0.5 + |initial_phase|`
    /// (`<= 1.0` frame) with zero cumulative drift.
    #[cfg(any(feature = "io", test))]
    pub(crate) fn offset_frames_rounded(&self, fps: f64) -> i64 {
        let aligned_offset_secs = if self.offset_0_secs < 0.0 {
            self.offset_0_secs / (1.0 + self.drift_ppm * 1e-6)
        } else {
            self.offset_0_secs
        };
        (aligned_offset_secs * fps).round() as i64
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
    UnconfirmedStart,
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
    let mut left_f: Vec<f64> = left.iter().map(|&s| f64::from(s)).collect();
    let mut right_f: Vec<f64> = right.iter().map(|&s| f64::from(s)).collect();
    if !normalize(&mut left_f) || !normalize(&mut right_f) {
        return Err(SyncError::NoSignal);
    }

    // Smoothly cap minimum overlap at half the shorter clip (up to 1.0 s) so short
    // clips near 1.0 s always retain a wide background lag window for PSR estimation.
    let min_len = left_f.len().min(right_f.len());
    let min_overlap = (min_len / 2).min(sample_rate as usize).max(1);
    let peak = gcc_phat_peak(&left_f, &right_f, sr, min_overlap)?;
    if peak.psr < MIN_PSR {
        return Err(SyncError::Ambiguous);
    }
    let near_tie = peak.competing_ratio >= MAX_COMPETING_RATIO;
    let block_len = (sample_rate as usize / 10).max(2);
    let mut compare_halves = false;
    if peak.competing_ratio >= MIN_COMPETING_RATIO {
        let primary = block_correlation(&left_f, &right_f, peak.lag, block_len).abs();
        let secondary = block_correlation(&left_f, &right_f, peak.competing_lag, block_len).abs();
        // Isolated reflections can have substantial waveform support. Demand
        // a wider margin for periodic peaks and strong secondary paths.
        let contested =
            near_tie || peak.symmetric_competitor || secondary >= MIN_SECONDARY_CORRELATION;
        let supported = secondary >= MIN_BLOCK_CORRELATION;
        if contested || supported {
            let close = secondary >= MAX_SECONDARY_RATIO * primary;
            if secondary >= primary || (contested && supported && close) {
                return Err(SyncError::Ambiguous);
            }
            // Drift can decorrelate both paths. Weak evidence for a contested
            // peak must favor the winner across the whole clip and both halves.
            compare_halves = contested && (primary < MIN_BLOCK_CORRELATION || close);
        }
    }
    if shared_loop(&left_f, &right_f, sr, block_len)? {
        return Err(SyncError::Ambiguous);
    }

    // Split the actual overlapping region into two halves and verify both independently
    // agree within ±15 ms so a single transient or periodic signal cannot pass.
    let (ov_l0, ov_r0, ov_len) = overlap_slice(left_f.len(), right_f.len(), peak.lag);
    let half = ov_len / 2;
    if half < (sample_rate as usize).div_ceil(4) {
        return Err(SyncError::Ambiguous);
    }
    let tol = (sample_rate as u64 * 15 / 1000).max(1);
    // When the strongest peaks nearly tie, both halves must establish a
    // lock independently. A ratio between two weak correlations is unreliable.
    let min_split_psr = if near_tie { MIN_PSR } else { 3.5 };
    for h in 0..2 {
        let mut l_norm = left_f[ov_l0 + h * half..ov_l0 + (h + 1) * half].to_vec();
        let mut r_norm = right_f[ov_r0 + h * half..ov_r0 + (h + 1) * half].to_vec();
        if !normalize(&mut l_norm) || !normalize(&mut r_norm) {
            return Err(SyncError::Ambiguous);
        }
        let sub = gcc_phat_peak(&l_norm, &r_norm, sr, 1)?;
        if sub.psr < min_split_psr || sub.lag.unsigned_abs() > tol {
            return Err(SyncError::Ambiguous);
        }
        if compare_halves {
            // Compare the same samples under both alignments. Trimming only
            // the competitor can make an extra click look like confirmation.
            let (l, r, n) = overlap_slice(half, half, peak.competing_lag - peak.lag);
            let support =
                |a, b| block_correlation(&l_norm[a..a + n], &r_norm[b..b + n], 0, block_len).abs();
            if support(l, r) >= support(l, l).min(support(r, r)) {
                return Err(SyncError::Ambiguous);
            }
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
/// Discard a single outlier only if exactly one triple fits. PSR measures
/// local correlation strength and cannot distinguish competing clock models.
pub(crate) fn fit_clock_drift(probes: &[DriftProbe]) -> Result<ClockSyncEstimate, SyncError> {
    let fit = fit_all(probes);
    if fit.is_ok() || probes.len() < 4 {
        return fit;
    }
    let mut candidates = (0..probes.len()).filter_map(|i| {
        let mut subset = probes.to_vec();
        subset.swap_remove(i);
        fit_all(&subset).ok().map(|est| (i, est))
    });
    match (candidates.next(), candidates.next()) {
        // Three later windows can all fall after a persistent timing step.
        (Some((0, _)), None) => Err(SyncError::UnconfirmedStart),
        (Some((_, est)), None) => Ok(est),
        _ => Err(SyncError::Ambiguous),
    }
}

fn corroborates_short_drift(probes: &[DriftProbe], slope: f64) -> bool {
    if probes.len() < 3 {
        return false;
    }
    // Probes arrive in search order. A packet step can pass the residual
    // check but leaves one interval flat. For slopes above the cap, staying
    // within 100 ppm of the fit also requires the same sign in every interval.
    let mut ordered = probes.to_vec();
    ordered.sort_unstable_by(|a, b| a.time_secs.total_cmp(&b.time_secs));
    ordered.windows(2).all(|pair| {
        let dt = pair[1].time_secs - pair[0].time_secs;
        let change = pair[1].offset_secs - pair[0].offset_secs;
        (change / dt - slope).abs() <= MAX_SHORT_DRIFT
    })
}

/// Fit without discarding any probes, including the independent early check.
pub(crate) fn fit_all(probes: &[DriftProbe]) -> Result<ClockSyncEstimate, SyncError> {
    // A fixed offset can absorb packet jitter. A slope extrapolates it,
    // so require leave-one-out predictions within half a frame at 60 fps.
    const JITTER_SECS: f64 = 0.025;
    const DRIFT_TOLERANCE_SECS: f64 = 0.5 / 60.0;
    const MAX_DRIFT: f64 = 500e-6;
    const MIN_BASELINE_SECS: f64 = 60.0;
    const FULL_BASELINE_SECS: f64 = 180.0;

    if probes.is_empty() {
        return Err(SyncError::Ambiguous);
    }
    let n = probes.len() as f64;
    let mean_t = probes.iter().map(|p| p.time_secs).sum::<f64>() / n;
    let mean_o = probes.iter().map(|p| p.offset_secs).sum::<f64>() / n;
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
    let fit_slope = baseline >= MIN_BASELINE_SECS
        && (baseline >= FULL_BASELINE_SECS
            || num.abs() <= MAX_SHORT_DRIFT * den
            || corroborates_short_drift(probes, num / den));
    let slope = if fit_slope { num / den } else { 0.0 };
    // An exact boundary fit can round just beyond the limit when subtracting offsets.
    if slope.abs() > MAX_DRIFT + f64::EPSILON {
        return Err(SyncError::Ambiguous);
    }
    let slope = slope.clamp(-MAX_DRIFT, MAX_DRIFT);
    let (parameters, tolerance) = if fit_slope {
        (2, DRIFT_TOLERANCE_SECS)
    } else {
        (1, JITTER_SECS)
    };
    if probes.len() > parameters {
        // Dividing the OLS residual by (1 - leverage) gives the error when
        // predicting this probe from all the others. Endpoints have high
        // leverage and can otherwise move the fitted line nearly undetected.
        for p in probes {
            let dt = p.time_secs - mean_t;
            let leverage = 1.0 / n + if fit_slope { dt * dt / den } else { 0.0 };
            let residual = p.offset_secs - mean_o - slope * dt;
            if residual.abs() > tolerance * (1.0 - leverage) {
                return Err(SyncError::Ambiguous);
            }
        }
    }
    Ok(ClockSyncEstimate {
        offset_0_secs: mean_o - slope * mean_t,
        drift_ppm: slope * 1e6,
        confidence: probes
            .iter()
            .map(|p| p.confidence)
            .fold(f64::INFINITY, f64::min),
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

/// A loop has the same period in both microphones. Reflections can move
/// both cross-correlation peaks away from that period.
fn shared_loop(left: &[f64], right: &[f64], sr: f64, block_len: usize) -> Result<bool, SyncError> {
    let min_period = (sr / 50.0).ceil() as usize; // 20 ms
    let max_period = left.len().min(right.len()) / 2;
    let mut planner = RealFftPlanner::new();
    let mut period = None;
    for signal in [left, right] {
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

        if period.is_none() {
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
        let Some(lag) = period else { return Ok(false) };
        // A loud burst can dominate the autocorrelation. Require sustained
        // repetition in the same band at this lag in both recordings.
        ifft.process(&mut spectrum, &mut buf)
            .map_err(|e| SyncError::FftError(e.to_string()))?;
        if block_correlation(&buf[..n], &buf[..n], lag as i64, block_len) < MIN_REPEAT_CORRELATION {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Average normalized correlation across 100 ms blocks so loud bursts
/// cannot dominate. First differences suppress low-frequency rumble.
fn block_correlation(left: &[f64], right: &[f64], lag: i64, block_len: usize) -> f64 {
    let (l, r, len) = overlap_slice(left.len(), right.len(), lag);
    let mut total = 0.0;
    let mut blocks = 0;
    for start in (1..len).step_by(block_len) {
        let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
        for i in start..(start + block_len).min(len) {
            let x = left[l + i] - left[l + i - 1];
            let y = right[r + i] - right[r + i - 1];
            xy += x * y;
            xx += x * x;
            yy += y * y;
        }
        if xx + yy > 1e-12 {
            total += xy / (xx * yy).sqrt().max(1e-12);
            blocks += 1;
        }
    }
    total / f64::from(blocks.max(1))
}

fn normalize(v: &mut [f64]) -> bool {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let std = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
    if std > 1e-10 {
        v.iter_mut().for_each(|x| *x = (*x - mean) / std);
        true
    } else {
        false
    }
}

/// Apply a 10% Tukey cosine taper to suppress rectangular window-edge leakage
/// under PHAT spectral whitening (which otherwise creates an artificial `lag = 0`
/// peak on strictly periodic signals).
fn apply_tukey_taper(buf: &mut [f64]) {
    let n = buf.len();
    let edge = (n / 20).max(1);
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
    competing_ratio: f64,
    competing_lag: i64,
    symmetric_competitor: bool,
}

/// Bandpass GCC-PHAT-β cross-correlation.
fn gcc_phat_peak(
    left: &[f64],
    right: &[f64],
    sr: f64,
    min_overlap: usize,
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
        }
    }
    if max_mag <= 1e-18 {
        return Err(SyncError::NoSignal);
    }
    // Whitening can turn leakage from a below-band tone into a sharp peak.
    // The FFT is unscaled and one-sided, and both inputs have unit variance.
    let full_power = fft_len as f64 * (left.len() as f64 * right.len() as f64).sqrt();
    if 2.0 * band_power < MIN_BAND_POWER_RATIO * full_power
        || band_power < MIN_EFFECTIVE_BINS * max_mag
    {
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
            if band_power < MIN_BINS_WITH_TONE * max_mag
                && l_spec[k].norm_sqr() * bin.norm_sqr() > max_bin_power
            {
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

    // Background statistics and competing peak outside ±15 ms guard band.
    let guard = ((sr * 0.015).ceil() as u64).max(1);
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    let mut competing = f64::NEG_INFINITY;
    let mut competing_lag = 0;
    for lag in lag_min..=lag_max {
        if lag.abs_diff(best_lag) <= guard {
            continue;
        }
        let v = corr[idx_for(lag)];
        sum += v;
        sum_sq += v * v;
        count += 1;
        if v > competing {
            competing = v;
            competing_lag = lag;
        }
    }
    if count < MIN_BACKGROUND_LAGS {
        return Err(SyncError::Ambiguous);
    }
    let mean = sum / count as f64;
    let var = (sum_sq / count as f64 - mean * mean).max(0.0);
    let psr = (peak_val - mean) / var.sqrt().max(1e-12);

    // Sparse periodic clicks can repeat above independent background noise
    // without dominating the energy of either recording.
    let mirror = 2 * best_lag - competing_lag;
    let symmetric_competitor = (lag_min..=lag_max).contains(&mirror)
        && corr[idx_for(mirror)] >= MIN_COMPETING_RATIO * peak_val;
    Ok(Peak {
        lag: best_lag,
        delta,
        psr,
        competing_ratio: competing / peak_val,
        competing_lag,
        symmetric_competitor,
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
    fn out_of_band_tones_do_not_mask_broadband_audio() {
        for (left_hz, right_hz) in [(50.0, 50.0), (6000.0, 6400.0)] {
            let mut left = prng_audio(48_000, 32);
            let mut right = left.clone();
            right.rotate_right(3600);
            for (audio, hz, phase) in [(&mut left, left_hz, 0.0), (&mut right, right_hz, 1.2)] {
                for (i, sample) in audio.iter_mut().enumerate() {
                    let angle = std::f64::consts::TAU * hz * i as f64 / 16_000.0;
                    *sample = 0.1 * *sample + (angle + phase).sin() as f32;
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
        let left = repeat(5600, 31);
        assert!(shared_loop(&left, &repeat(5600, 32), 16_000.0, 1600).unwrap());
        assert!(!shared_loop(&left, &repeat(7200, 32), 16_000.0, 1600).unwrap());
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
        for (mut left, level) in [
            (prng_audio(16_000, 31).repeat(3), 0.02),
            (click.repeat(3), 0.02),
            (click.repeat(6), 0.05),
        ] {
            let mut right = left.clone();
            right.rotate_right(320);
            assert!(matches!(
                estimate_audio_offset(&left, &right, 16_000),
                Err(SyncError::Ambiguous)
            ));
            // Independent noise between clicks is not evidence of a unique delay.
            let len = left.len();
            for (signal, seed) in [(&mut left, 2), (&mut right, 3)] {
                for (sample, noise) in signal.iter_mut().zip(prng_audio(len, seed)) {
                    *sample += level * noise;
                }
            }
            assert!(matches!(
                estimate_audio_offset(&left, &right, 16_000),
                Err(SyncError::Ambiguous)
            ));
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
        let mut left = prng_audio(160_000, 2);
        let mut right = prng_audio(left.len(), 3);
        for (i, sample) in right.iter_mut().enumerate() {
            *sample += 0.25 * left[(i + left.len() - 35_606) % left.len()];
        }
        for (signal, start, gain) in [(&mut left, 3200, 1.0), (&mut right, 38_806, 8.0)] {
            for (i, sample) in signal.iter_mut().enumerate() {
                *sample *= 0.006;
                if i >= start && (i - start) % 32_000 < 1600 {
                    let phase = std::f64::consts::TAU * 2800.0 * (i - start) as f64 / 16_000.0;
                    *sample += (0.28 * phase.sin()) as f32;
                }
                *sample = (*sample * gain).clamp(-1.0, 1.0);
            }
        }
        let result = estimate_audio_offset(&left, &right, 16_000);
        assert!(matches!(result, Err(SyncError::Ambiguous)), "{result:?}");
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
                        Err(SyncError::UnconfirmedStart)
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
        for hz in [120.0, 280.0, 290.0, 295.0] {
            let tone: Vec<_> = (0..19_200)
                .map(|i| {
                    let phase = std::f64::consts::TAU * hz * f64::from(i) / 16_000.0;
                    (20_000.0 * phase.sin()).round() as f32 / 32768.0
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
            gcc_phat_peak(&signal, &signal, 16_000.0, 241),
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
            let offset = est.offset_frames_rounded(fps);
            let sync = reco_core::calibration::FrameSync::new(offset, est.drift_ppm).unwrap();
            let d = drift_ppm * 1e-6;
            let l0 = sync.camera_frame(2, 0, 0).unwrap();
            let r0 = sync.camera_frame(2, 1, 0).unwrap();
            let true_r0 = ((1.0 + d) * (l0 as f64 / fps) + offset_0_secs) * fps;
            let initial_phase_err = (r0 as f64 - true_r0).abs();
            assert!(initial_phase_err <= 0.5 + 1e-6);
            for n in [0_u64, 300, 13_000, 15_000, 45_000, 81_000] {
                let l = sync.camera_frame(2, 0, n).unwrap();
                let r = sync.camera_frame(2, 1, n).unwrap();
                let ideal_from_offset = sync.right_start() as f64 + (n as f64) * (1.0 + d);
                assert!(
                    (r as f64 - ideal_from_offset).abs() <= 0.5 + 1e-6,
                    "offset_0={offset_0_secs}, drift={drift_ppm}, n={n}: r={r} vs quantized ideal={ideal_from_offset}"
                );
                let true_r = ((1.0 + d) * (l as f64 / fps) + offset_0_secs) * fps;
                assert!(
                    (r as f64 - true_r).abs() <= 0.5 + initial_phase_err + 1e-6,
                    "offset_0={offset_0_secs}, drift={drift_ppm}, n={n}: r={r} vs true_r={true_r}"
                );
            }
        }
    }
}
