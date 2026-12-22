//! Real-time audio cleanup DSP stages: wind high-pass filtering and causal loudness leveling.
//!
//! All stages operate in-place on planar `f32` audio buffers with zero allocations in the
//! hot path and sanitize non-finite inputs so corrupt samples never poison filter state.

use std::f64::consts::{FRAC_1_SQRT_2, TAU};

use crate::output::{
    AudioCleanupConfig, MAX_COMMENTARY_GAIN_DB, MIN_COMMENTARY_DUCKING_DB, MIN_COMMENTARY_GAIN_DB,
};

/// Maximum normalized cutoff frequency (`cutoff / sample_rate`) permitted for stable
/// bilinear-transformed biquad filtering.
const MAX_CUTOFF_RATIO: f64 = 0.45;

/// Target RMS loudness in dBFS (`10^(-18/20) ≈ 0.1259`).
const LEVELER_TARGET_RMS_DB: f64 = -18.0;
/// Maximum automatic gain boost in dB.
const LEVELER_MAX_GAIN_DB: f64 = 12.0;
/// Maximum automatic gain attenuation in dB.
const LEVELER_MIN_GAIN_DB: f64 = -12.0;
/// Noise-gate center threshold in dBFS: quiet silence / low wind floor stays unboosted.
const LEVELER_GATE_THRESHOLD_DB: f64 = -50.0;
/// Half-width of the smooth noise-gate transition band in dB (`[-53, -47]` dBFS).
const LEVELER_GATE_HALF_WIDTH_DB: f64 = 3.0;
/// Noise-gate hold duration after signal drops below threshold before releasing gain to `1.0`.
const LEVELER_GATE_HOLD_SECS: f64 = 0.100;
/// Fast symmetric mean-square averaging window (10 ms) to remove 2x-carrier AC ripple
/// before asymmetric attack/release RMS envelope tracking.
const LEVELER_RMS_AVG_SECS: f64 = 0.010;
/// RMS envelope attack time constant in seconds.
const LEVELER_ATTACK_SECS: f64 = 0.050;
/// RMS envelope release time constant in seconds.
const LEVELER_RELEASE_SECS: f64 = 0.400;
/// Fast gate RMS detector attack time constant in seconds.
const LEVELER_GATE_ATTACK_SECS: f64 = 0.020;
/// Fast gate RMS detector release time constant in seconds.
const LEVELER_GATE_RELEASE_SECS: f64 = 0.080;
/// Gain-reduction slew time constant in seconds (fast response to loud transients).
const LEVELER_GAIN_DOWN_SECS: f64 = 0.020;
/// Gain-increase slew time constant in seconds (smooth boost without zipper noise).
const LEVELER_GAIN_UP_SECS: f64 = 0.150;
/// Peak limiter ceiling (`-1.0` dBFS ≈ `0.89125`).
const LIMITER_CEILING: f64 = 0.891_250_938_133_745_6;
/// Linear threshold below which the soft-knee limiter is strictly unity (`-3.0` dBFS ≈ `0.70795`).
const LIMITER_KNEE_START: f64 = 0.707_945_784_384_137_9;
/// Headroom between knee onset and hard asymptote ceiling.
const LIMITER_HEADROOM: f64 = LIMITER_CEILING - LIMITER_KNEE_START;
/// Lower clamp for amplitude-to-dB conversion so exact silence stays finite (`-160` dBFS).
const MIN_RMS_FLOOR: f64 = 1e-8;

/// Commentary RMS symmetric averaging window (10 ms) to smooth 2x-carrier AC ripple.
const COMMENTARY_RMS_AVG_SECS: f64 = 0.010;
/// Commentary RMS envelope attack time constant (20 ms).
const COMMENTARY_ATTACK_SECS: f64 = 0.020;
/// Commentary RMS envelope release time constant (30 ms detector decay before hold + gain release).
const COMMENTARY_RELEASE_SECS: f64 = 0.030;
/// Commentary voice-activity center threshold in dBFS (`-38.0` dBFS).
const COMMENTARY_VOICE_THRESHOLD_DB: f64 = -38.0;
/// Half-width of the smooth voice-activity transition band in dB (`[-41, -35]` dBFS).
const COMMENTARY_VOICE_HALF_WIDTH_DB: f64 = 3.0;
/// Hold time in seconds after commentary drops below threshold so syllables do not chatter.
const COMMENTARY_HOLD_SECS: f64 = 0.060;
/// Ducking attenuation attack time constant in seconds (fast 20 ms dip on speech onset).
const COMMENTARY_DUCK_ATTACK_SECS: f64 = 0.020;
/// Ducking recovery release time constant in seconds (smooth recovery within ~0.5 s).
const COMMENTARY_DUCK_RELEASE_SECS: f64 = 0.120;

/// Sanitize a single input sample, replacing NaN or ±Inf with `0.0`.
#[inline]
fn sanitize(sample: f32) -> f64 {
    if sample.is_finite() {
        f64::from(sample)
    } else {
        0.0
    }
}

/// Transparent `-1.0 dBFS` soft-knee peak limiter scale factor for a linked peak magnitude.
#[inline]
fn soft_knee_limiter_scale(peak: f64) -> f64 {
    if peak > LIMITER_KNEE_START && peak.is_finite() {
        let excess = peak - LIMITER_KNEE_START;
        let limited_peak =
            LIMITER_KNEE_START + LIMITER_HEADROOM * (excess / LIMITER_HEADROOM).tanh();
        limited_peak / peak
    } else {
        1.0
    }
}

/// Per-sample exponential smoothing coefficient for a scalar time constant `tau_secs`.
fn scalar_smoothing_alpha(tau_secs: f64, sample_rate: u32) -> f64 {
    1.0 - (-1.0 / (tau_secs * f64::from(sample_rate))).exp()
}

/// 2nd-order Butterworth high-pass filter using Direct Form II Transposed.
///
/// Coefficients are derived in `f64` from the RBJ Audio EQ Cookbook (`Q = 1 / sqrt(2)`)
/// for numerical stability at low cutoff frequencies (e.g. `20..500 Hz` at `48 kHz`).
#[derive(Debug, Clone)]
pub struct BiquadHighPass {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    /// Independent `[z1, z2]` Direct Form II Transposed delay state per channel.
    state: Vec<[f64; 2]>,
}

impl BiquadHighPass {
    /// Construct a 2nd-order Butterworth high-pass filter for `channels` independent channels.
    pub fn new(cutoff_hz: f32, sample_rate: u32, channels: usize) -> Result<Self, String> {
        if sample_rate == 0 {
            return Err("audio sample rate must be greater than zero".into());
        }
        if channels == 0 {
            return Err("audio channel count must be greater than zero".into());
        }
        if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 {
            return Err(format!(
                "high-pass cutoff must be finite and positive, got {cutoff_hz}"
            ));
        }
        let fc = f64::from(cutoff_hz);
        let fs = f64::from(sample_rate);
        if fc >= MAX_CUTOFF_RATIO * fs {
            return Err(format!(
                "high-pass cutoff {cutoff_hz} Hz must be below 0.45 * sample_rate ({:.1} Hz)",
                MAX_CUTOFF_RATIO * fs
            ));
        }

        let omega0 = TAU * fc / fs;
        let cos_w0 = omega0.cos();
        let sin_w0 = omega0.sin();
        let alpha = sin_w0 / (2.0 * FRAC_1_SQRT_2);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) * 0.5) / a0;
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = ((1.0 + cos_w0) * 0.5) / a0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Ok(Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            state: vec![[0.0; 2]; channels],
        })
    }

    /// Filter planar `f32` channels in-place with zero heap allocations.
    pub fn process_planar(&mut self, planes: &mut [&mut [f32]]) {
        let count = planes.len().min(self.state.len());
        for (plane, z) in planes.iter_mut().take(count).zip(self.state.iter_mut()) {
            let mut z1 = z[0];
            let mut z2 = z[1];
            for sample in plane.iter_mut() {
                let x = sanitize(*sample);
                let y = self.b0 * x + z1;
                z1 = self.b1 * x - self.a1 * y + z2;
                z2 = self.b2 * x - self.a2 * y;
                if !y.is_finite() || !z1.is_finite() || !z2.is_finite() {
                    z1 = 0.0;
                    z2 = 0.0;
                    *sample = 0.0;
                } else {
                    *sample = y.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
                }
            }
            z[0] = z1;
            z[1] = z2;
        }
    }

    /// Clear all per-channel filter delay state (call after a timeline discontinuity).
    pub fn reset(&mut self) {
        for z in &mut self.state {
            *z = [0.0; 2];
        }
    }
}

/// Real-time causal multi-channel loudness leveler with noise gate and soft-knee peak limiter.
///
/// Tracks linked multi-channel RMS power (`50 ms` attack / `400 ms` release) so stereo L/R
/// balance is never shifted, gates gain smoothly back toward unity below `-50 dBFS` so
/// silence and low wind floors are never boosted, targets `-18 dBFS` RMS within `[-12, +12] dB`,
/// and applies a linked transparent soft-knee limiter strictly bounded by `-1.0 dBFS`.
#[derive(Debug, Clone)]
pub struct LoudnessLeveler {
    channels: usize,
    alpha_rms_avg: f64,
    alpha_attack: f64,
    alpha_release: f64,
    alpha_gate_attack: f64,
    alpha_gate_release: f64,
    alpha_gain_down: f64,
    alpha_gain_up: f64,
    hold_max_samples: usize,
    /// Symmetric short-window linked mean-square power (removes 2x-carrier sine ripple).
    ms_avg: f64,
    /// Smoothed linked RMS amplitude for loudness estimation (`50 ms` attack / `400 ms` release).
    env_rms: f64,
    /// Faster smoothed linked RMS amplitude for noise-gate detection.
    gate_rms: f64,
    /// Remaining noise-gate hold samples after dropping below threshold.
    hold_remaining: usize,
    /// Last active desired gain in dB latched before entering gate hold.
    held_gain_db: f64,
    /// Current slewed linear gain in dB (`0.0` = unity).
    current_gain_db: f64,
}

impl LoudnessLeveler {
    /// Construct a causal loudness leveler for `sample_rate` Hz and `channels` linked channels.
    pub fn new(sample_rate: u32, channels: usize) -> Result<Self, String> {
        if sample_rate == 0 {
            return Err("audio sample rate must be greater than zero".into());
        }
        if channels == 0 {
            return Err("audio channel count must be greater than zero".into());
        }
        Ok(Self {
            channels,
            alpha_rms_avg: scalar_smoothing_alpha(LEVELER_RMS_AVG_SECS, sample_rate),
            alpha_attack: scalar_smoothing_alpha(LEVELER_ATTACK_SECS, sample_rate),
            alpha_release: scalar_smoothing_alpha(LEVELER_RELEASE_SECS, sample_rate),
            alpha_gate_attack: scalar_smoothing_alpha(LEVELER_GATE_ATTACK_SECS, sample_rate),
            alpha_gate_release: scalar_smoothing_alpha(LEVELER_GATE_RELEASE_SECS, sample_rate),
            alpha_gain_down: scalar_smoothing_alpha(LEVELER_GAIN_DOWN_SECS, sample_rate),
            alpha_gain_up: scalar_smoothing_alpha(LEVELER_GAIN_UP_SECS, sample_rate),
            hold_max_samples: (LEVELER_GATE_HOLD_SECS * f64::from(sample_rate)).round() as usize,
            ms_avg: 0.0,
            env_rms: 0.0,
            gate_rms: 0.0,
            hold_remaining: 0,
            held_gain_db: 0.0,
            current_gain_db: 0.0,
        })
    }

    /// Process planar `f32` channels in-place with zero heap allocations.
    pub fn process_planar(&mut self, planes: &mut [&mut [f32]]) {
        let ch_count = planes.len().min(self.channels);
        if ch_count == 0 {
            return;
        }
        let samples = planes[..ch_count]
            .iter()
            .map(|p| p.len())
            .min()
            .unwrap_or(0);
        if samples == 0 {
            return;
        }
        let inv_ch = 1.0 / ch_count as f64;
        let gate_low_db = LEVELER_GATE_THRESHOLD_DB - LEVELER_GATE_HALF_WIDTH_DB;
        let gate_span_db = 2.0 * LEVELER_GATE_HALF_WIDTH_DB;

        for i in 0..samples {
            // 1. Linked instantaneous mean-square power averaged symmetrically over 10 ms.
            let mut sum_sq = 0.0;
            for plane in planes.iter().take(ch_count) {
                let x = sanitize(plane[i]);
                sum_sq += x * x;
            }
            let power = sum_sq * inv_ch;
            self.ms_avg += self.alpha_rms_avg * (power - self.ms_avg);
            let inst_rms = self.ms_avg.max(0.0).sqrt();

            // 2. Update loudness RMS envelope (50 ms attack, 400 ms release) and fast gate detector.
            let env_alpha = if inst_rms > self.env_rms {
                self.alpha_attack
            } else {
                self.alpha_release
            };
            self.env_rms += env_alpha * (inst_rms - self.env_rms);

            let gate_alpha = if inst_rms > self.gate_rms {
                self.alpha_gate_attack
            } else {
                self.alpha_gate_release
            };
            self.gate_rms += gate_alpha * (inst_rms - self.gate_rms);

            let rms_db = 20.0 * self.env_rms.max(MIN_RMS_FLOOR).log10();
            let gate_db = 20.0 * self.gate_rms.max(MIN_RMS_FLOOR).log10();

            // 3. Compute gated desired gain in dB (returns smoothly to 0 dB = unity below gate).
            let raw_gain_db =
                (LEVELER_TARGET_RMS_DB - rms_db).clamp(LEVELER_MIN_GAIN_DB, LEVELER_MAX_GAIN_DB);
            let desired_gain_db = if gate_db >= LEVELER_GATE_THRESHOLD_DB {
                self.hold_remaining = self.hold_max_samples;
                let blend = ((gate_db - gate_low_db) / gate_span_db).clamp(0.0, 1.0);
                let gated = raw_gain_db * blend;
                self.held_gain_db = gated;
                gated
            } else if self.hold_remaining > 0 {
                self.hold_remaining -= 1;
                // Hold the last active gain across brief speech pauses without boosting noise.
                self.held_gain_db
            } else {
                let blend = ((gate_db - gate_low_db) / gate_span_db).clamp(0.0, 1.0);
                raw_gain_db * blend
            };

            // 4. Per-sample gain slew to prevent zipper noise.
            let gain_alpha = if desired_gain_db < self.current_gain_db {
                self.alpha_gain_down
            } else {
                self.alpha_gain_up
            };
            self.current_gain_db += gain_alpha * (desired_gain_db - self.current_gain_db);
            let linear_gain = 10.0_f64.powf(self.current_gain_db / 20.0);

            // 5. Linked transparent soft-knee peak limiter (strictly bounded within [-ceiling, +ceiling]).
            let mut peak = 0.0_f64;
            for plane in planes.iter().take(ch_count) {
                let scaled = (sanitize(plane[i]) * linear_gain).abs();
                if scaled > peak {
                    peak = scaled;
                }
            }
            let total_gain = linear_gain * soft_knee_limiter_scale(peak);

            for plane in planes.iter_mut().take(ch_count) {
                let y = (sanitize(plane[i]) * total_gain).clamp(-LIMITER_CEILING, LIMITER_CEILING);
                plane[i] = y as f32;
            }
        }
    }

    /// Reset envelope, gate, and gain state (call after a timeline discontinuity).
    pub fn reset(&mut self) {
        self.ms_avg = 0.0;
        self.env_rms = 0.0;
        self.gate_rms = 0.0;
        self.hold_remaining = 0;
        self.held_gain_db = 0.0;
        self.current_gain_db = 0.0;
    }
}

/// Combined real-time audio cleanup chain: optional wind high-pass filter followed by
/// optional causal loudness leveler.
///
/// High-pass filtering always runs before leveling so low-frequency wind rumble cannot
/// pump the leveler envelope.
#[derive(Debug, Clone)]
pub struct AudioCleanupProcessor {
    highpass: Option<BiquadHighPass>,
    leveler: Option<LoudnessLeveler>,
}

impl AudioCleanupProcessor {
    /// Validate `config` and construct an audio cleanup processor for `sample_rate` Hz and
    /// `channels` planar channels.
    pub fn new(
        config: AudioCleanupConfig,
        sample_rate: u32,
        channels: usize,
    ) -> Result<Self, String> {
        config.validate()?;
        if sample_rate == 0 {
            return Err("audio sample rate must be greater than zero".into());
        }
        if channels == 0 {
            return Err("audio channel count must be greater than zero".into());
        }
        let highpass = match config.highpass_hz {
            Some(hz) => Some(BiquadHighPass::new(hz, sample_rate, channels)?),
            None => None,
        };
        let leveler = if config.leveler {
            Some(LoudnessLeveler::new(sample_rate, channels)?)
        } else {
            None
        };
        Ok(Self { highpass, leveler })
    }

    /// Process planar `f32` audio buffers in-place with zero heap allocations.
    pub fn process_planar(&mut self, planes: &mut [&mut [f32]]) {
        if let Some(hpf) = &mut self.highpass {
            hpf.process_planar(planes);
        }
        if let Some(leveler) = &mut self.leveler {
            leveler.process_planar(planes);
        }
    }

    /// Clear all internal filter and envelope state (e.g. after a gap or discontinuity).
    pub fn reset(&mut self) {
        if let Some(hpf) = &mut self.highpass {
            hpf.reset();
        }
        if let Some(leveler) = &mut self.leveler {
            leveler.reset();
        }
    }
}

/// Real-time commentary mixer with linked RMS voice-activity auto-ducking and soft-knee limiting.
///
/// Tracks linked multi-channel commentary RMS power, smoothly attenuates the primary bed by
/// `ducking_db` while commentary voice exceeds `-38.0 dBFS` (with smooth hold/release to avoid
/// syllable chatter), sums the scaled commentary track, and applies a linked `-1.0 dBFS`
/// soft-knee peak limiter so mixed output never hard-clips and preserves stereo L/R balance.
#[derive(Debug, Clone)]
pub struct CommentaryMixer {
    commentary_gain: f64,
    ducking_db: f64,
    alpha_rms_avg: f64,
    alpha_attack: f64,
    alpha_release: f64,
    alpha_duck_down: f64,
    alpha_duck_up: f64,
    hold_max_samples: usize,
    /// Symmetric short-window linked commentary mean-square power.
    comm_ms_avg: f64,
    /// Smoothed linked commentary RMS amplitude.
    comm_env_rms: f64,
    /// Remaining voice-activity hold samples after commentary drops below threshold.
    hold_remaining: usize,
    /// Current slewed bed attenuation in dB (`<= 0.0`, where `0.0` is unity gain).
    current_bed_db: f64,
}

impl CommentaryMixer {
    /// Construct a commentary mixer with `gain_db` in `-24.0..=24.0`, `ducking_db` in
    /// `-24.0..=0.0`, and `sample_rate > 0`.
    pub fn new(gain_db: f32, ducking_db: f32, sample_rate: u32) -> Result<Self, String> {
        if sample_rate == 0 {
            return Err("audio sample rate must be greater than zero".into());
        }
        if !gain_db.is_finite()
            || !(MIN_COMMENTARY_GAIN_DB..=MAX_COMMENTARY_GAIN_DB).contains(&gain_db)
        {
            return Err(format!(
                "commentary gain must be finite and within {MIN_COMMENTARY_GAIN_DB}..={MAX_COMMENTARY_GAIN_DB} dB, got {gain_db}"
            ));
        }
        if !ducking_db.is_finite() || !(MIN_COMMENTARY_DUCKING_DB..=0.0).contains(&ducking_db) {
            return Err(format!(
                "commentary ducking must be finite and within {MIN_COMMENTARY_DUCKING_DB}..=0.0 dB, got {ducking_db}"
            ));
        }
        Ok(Self {
            commentary_gain: 10.0_f64.powf(f64::from(gain_db) / 20.0),
            ducking_db: f64::from(ducking_db),
            alpha_rms_avg: scalar_smoothing_alpha(COMMENTARY_RMS_AVG_SECS, sample_rate),
            alpha_attack: scalar_smoothing_alpha(COMMENTARY_ATTACK_SECS, sample_rate),
            alpha_release: scalar_smoothing_alpha(COMMENTARY_RELEASE_SECS, sample_rate),
            alpha_duck_down: scalar_smoothing_alpha(COMMENTARY_DUCK_ATTACK_SECS, sample_rate),
            alpha_duck_up: scalar_smoothing_alpha(COMMENTARY_DUCK_RELEASE_SECS, sample_rate),
            hold_max_samples: (COMMENTARY_HOLD_SECS * f64::from(sample_rate)).round() as usize,
            comm_ms_avg: 0.0,
            comm_env_rms: 0.0,
            hold_remaining: 0,
            current_bed_db: 0.0,
        })
    }

    /// Mix `commentary` into `bed` in-place with zero heap allocations.
    ///
    /// Non-finite samples in either track are sanitized to `0.0`. If `commentary` has a
    /// single channel while `bed` is multi-channel, mono commentary is mixed equally into
    /// every output channel.
    pub fn mix_planar(&mut self, bed: &mut [&mut [f32]], commentary: &[&[f32]]) {
        let bed_ch = bed.len();
        if bed_ch == 0 {
            return;
        }
        let comm_ch = commentary.len();
        let bed_len = bed.iter().map(|p| p.len()).min().unwrap_or(0);
        let samples = if comm_ch == 0 {
            bed_len
        } else {
            let comm_len = commentary.iter().map(|p| p.len()).min().unwrap_or(0);
            bed_len.min(comm_len)
        };
        if samples == 0 {
            return;
        }

        let inv_comm_ch = if comm_ch > 0 {
            1.0 / comm_ch as f64
        } else {
            0.0
        };
        let thresh_low_db = COMMENTARY_VOICE_THRESHOLD_DB - COMMENTARY_VOICE_HALF_WIDTH_DB;
        let thresh_span_db = 2.0 * COMMENTARY_VOICE_HALF_WIDTH_DB;

        for i in 0..samples {
            // 1. Linked multi-channel RMS envelope of commentary.
            let mut comm_sum_sq = 0.0;
            for plane in commentary {
                let c = sanitize(plane[i]);
                comm_sum_sq += c * c;
            }
            let power = comm_sum_sq * inv_comm_ch;
            self.comm_ms_avg += self.alpha_rms_avg * (power - self.comm_ms_avg);
            let inst_rms = self.comm_ms_avg.max(0.0).sqrt();

            let env_alpha = if inst_rms > self.comm_env_rms {
                self.alpha_attack
            } else {
                self.alpha_release
            };
            self.comm_env_rms += env_alpha * (inst_rms - self.comm_env_rms);
            let comm_db = 20.0 * self.comm_env_rms.max(MIN_RMS_FLOOR).log10();

            // 2. Smooth voice-activity ducking target with anti-chatter hold.
            let target_bed_db = if self.ducking_db == 0.0 {
                0.0
            } else if comm_db >= COMMENTARY_VOICE_THRESHOLD_DB {
                self.hold_remaining = self.hold_max_samples;
                let blend = ((comm_db - thresh_low_db) / thresh_span_db).clamp(0.0, 1.0);
                self.ducking_db * blend
            } else if self.hold_remaining > 0 {
                self.hold_remaining -= 1;
                self.ducking_db
            } else {
                let blend = ((comm_db - thresh_low_db) / thresh_span_db).clamp(0.0, 1.0);
                self.ducking_db * blend
            };

            let duck_alpha = if target_bed_db < self.current_bed_db {
                self.alpha_duck_down
            } else {
                self.alpha_duck_up
            };
            self.current_bed_db += duck_alpha * (target_bed_db - self.current_bed_db);
            let bed_gain = 10.0_f64.powf(self.current_bed_db / 20.0);

            // 3. Linked peak check over summed channels before applying soft-knee limiter.
            let comm_sample = |ch: usize| -> f64 {
                if ch < comm_ch {
                    sanitize(commentary[ch][i])
                } else if comm_ch == 1 {
                    sanitize(commentary[0][i])
                } else {
                    0.0
                }
            };

            let mut peak = 0.0_f64;
            for (ch, plane) in bed.iter().enumerate() {
                let mixed = sanitize(plane[i]) * bed_gain + comm_sample(ch) * self.commentary_gain;
                let mag = mixed.abs();
                if mag > peak {
                    peak = mag;
                }
            }
            let limiter_scale = soft_knee_limiter_scale(peak);

            for (ch, plane) in bed.iter_mut().enumerate() {
                let mixed = sanitize(plane[i]) * bed_gain + comm_sample(ch) * self.commentary_gain;
                let limited = (mixed * limiter_scale).clamp(-LIMITER_CEILING, LIMITER_CEILING);
                plane[i] = limited as f32;
            }
        }
    }

    /// Reset commentary envelope, voice hold, and bed ducking state.
    pub fn reset(&mut self) {
        self.comm_ms_avg = 0.0;
        self.comm_env_rms = 0.0;
        self.hold_remaining = 0;
        self.current_bed_db = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(freq_hz: f64, amplitude: f32, sample_rate: u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f64 / f64::from(sample_rate);
                amplitude * (TAU * freq_hz * t).sin() as f32
            })
            .collect()
    }

    fn rms(samples: &[f32]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        (sum / samples.len() as f64).sqrt()
    }

    fn db(ratio: f64) -> f64 {
        20.0 * ratio.max(1e-12).log10()
    }

    #[test]
    fn config_validation_and_nyquist_checks() {
        assert!(!AudioCleanupConfig::default().is_enabled());
        assert!(AudioCleanupConfig::wind_default().is_enabled());
        assert!(AudioCleanupConfig::standard().is_enabled());
        assert_eq!(AudioCleanupConfig::wind_default().highpass_hz, Some(100.0));
        assert!(!AudioCleanupConfig::wind_default().leveler);
        assert_eq!(AudioCleanupConfig::standard().highpass_hz, Some(100.0));
        assert!(AudioCleanupConfig::standard().leveler);

        for valid_hz in [20.0, 80.0, 100.0, 250.0, 500.0] {
            let cfg = AudioCleanupConfig {
                highpass_hz: Some(valid_hz),
                leveler: false,
            };
            assert!(cfg.validate().is_ok(), "expected {valid_hz} Hz to be valid");
        }

        for invalid_hz in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -50.0,
            10.0,
            19.9,
            500.1,
            600.0,
        ] {
            let cfg = AudioCleanupConfig {
                highpass_hz: Some(invalid_hz),
                leveler: false,
            };
            assert!(
                cfg.validate().is_err(),
                "expected {invalid_hz} Hz to be rejected"
            );
            assert!(AudioCleanupProcessor::new(cfg, 48_000, 2).is_err());
        }

        // Nyquist rejection: 500 Hz at 1000 Hz sample rate exceeds 0.45 * sample_rate (450 Hz).
        let nyquist_cfg = AudioCleanupConfig {
            highpass_hz: Some(500.0),
            leveler: false,
        };
        assert!(nyquist_cfg.validate().is_ok());
        assert!(AudioCleanupProcessor::new(nyquist_cfg, 1_000, 2).is_err());
        assert!(AudioCleanupProcessor::new(AudioCleanupConfig::standard(), 0, 2).is_err());
        assert!(AudioCleanupProcessor::new(AudioCleanupConfig::standard(), 48_000, 0).is_err());
    }

    #[test]
    fn butterworth_highpass_attenuation_and_stereo_independence() {
        let sr = 48_000;
        let len = sr as usize; // 1.0 s

        let measure_gain_db = |freq_hz: f64| -> f64 {
            let mut hpf = BiquadHighPass::new(100.0, sr, 1).unwrap();
            let input = sine_wave(freq_hz, 0.5, sr, len);
            let mut buf = input.clone();
            let mut planes = [buf.as_mut_slice()];
            hpf.process_planar(&mut planes);
            // Measure steady-state second half to exclude initial filter transient.
            let in_rms = rms(&input[len / 2..]);
            let out_rms = rms(&buf[len / 2..]);
            db(out_rms / in_rms)
        };

        let g_30 = measure_gain_db(30.0);
        let g_100 = measure_gain_db(100.0);
        let g_1k = measure_gain_db(1_000.0);

        assert!(
            g_30 < -18.0,
            "expected 30 Hz attenuation > 18 dB, got {g_30:.2} dB"
        );
        assert!(
            (g_100 - (-3.01)).abs() < 0.5,
            "expected 100 Hz gain near -3 dB (±0.5 dB), got {g_100:.2} dB"
        );
        assert!(
            g_1k.abs() < 0.2,
            "expected 1 kHz passband within ±0.2 dB, got {g_1k:.2} dB"
        );

        // Stereo channels must produce identical outputs on identical inputs and remain independent.
        let mut stereo = BiquadHighPass::new(100.0, sr, 2).unwrap();
        let mut left = sine_wave(1_000.0, 0.5, sr, 4096);
        let mut right = left.clone();
        {
            let mut planes = [left.as_mut_slice(), right.as_mut_slice()];
            stereo.process_planar(&mut planes);
        }
        assert_eq!(left, right);

        // Independent channel state: quiet left and strong right must not leak across channels.
        stereo.reset();
        let mut ch0 = vec![0.0f32; 4096];
        let mut ch1 = sine_wave(1_000.0, 0.8, sr, 4096);
        {
            let mut planes = [ch0.as_mut_slice(), ch1.as_mut_slice()];
            stereo.process_planar(&mut planes);
        }
        assert!(ch0.iter().all(|&s| s == 0.0));
        assert!(rms(&ch1[1024..]) > 0.5);
    }

    #[test]
    fn loudness_leveler_boosts_quiet_attenuates_hot_gates_noise_limits_transients_and_preserves_stereo()
     {
        let sr = 48_000;
        let len = (sr as usize) * 2; // 2.0 s

        // 1. Quiet -30 dBFS RMS 1 kHz tone -> boosted toward -18 dBFS target (within ±2 dB, <= +12 dB cap).
        {
            let mut lvl = LoudnessLeveler::new(sr, 1).unwrap();
            let target_rms = 10.0_f64.powf(-30.0 / 20.0);
            let peak_amp = (target_rms * std::f64::consts::SQRT_2) as f32;
            let mut buf = sine_wave(1_000.0, peak_amp, sr, len);
            let in_rms_db = db(rms(&buf[len / 2..]));
            let mut planes = [buf.as_mut_slice()];
            lvl.process_planar(&mut planes);
            let out_rms_db = db(rms(&buf[len / 2..]));
            let boost_db = out_rms_db - in_rms_db;
            assert!(
                (out_rms_db - LEVELER_TARGET_RMS_DB).abs() <= 2.0,
                "quiet tone out_rms_db={out_rms_db:.2} not within ±2 dB of {LEVELER_TARGET_RMS_DB}"
            );
            assert!(
                boost_db <= LEVELER_MAX_GAIN_DB + 0.1,
                "boost {boost_db:.2} dB exceeded +{LEVELER_MAX_GAIN_DB} dB cap"
            );
        }

        // 2. Hot -3 dBFS peak (≈ -6 dBFS RMS) tone -> attenuated toward -18 dBFS without clipping.
        {
            let mut lvl = LoudnessLeveler::new(sr, 1).unwrap();
            let peak_amp = 10.0_f64.powf(-3.0 / 20.0) as f32;
            let mut buf = sine_wave(1_000.0, peak_amp, sr, len);
            let in_rms_db = db(rms(&buf[len / 2..]));
            let mut planes = [buf.as_mut_slice()];
            lvl.process_planar(&mut planes);
            let out_rms_db = db(rms(&buf[len / 2..]));
            let max_peak = buf.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            assert!(
                out_rms_db < in_rms_db - 8.0,
                "hot tone not attenuated enough: in={in_rms_db:.2} out={out_rms_db:.2}"
            );
            assert!(
                (out_rms_db - LEVELER_TARGET_RMS_DB).abs() <= 2.0,
                "hot tone out_rms_db={out_rms_db:.2} not near target {LEVELER_TARGET_RMS_DB}"
            );
            assert!(
                max_peak <= LIMITER_CEILING as f32 + 1e-5,
                "hot tone clipped: peak={max_peak}"
            );
        }

        // 3. Silence and -60 dBFS noise floor below -50 dBFS gate stay unboosted (gain ≈ 1.0).
        {
            let mut lvl = LoudnessLeveler::new(sr, 1).unwrap();
            let mut silence = vec![0.0f32; sr as usize];
            {
                let mut planes = [silence.as_mut_slice()];
                lvl.process_planar(&mut planes);
            }
            assert!(silence.iter().all(|&s| s == 0.0));

            let noise_amp = 10.0_f64.powf(-60.0 / 20.0) as f32;
            let mut floor = sine_wave(440.0, noise_amp, sr, sr as usize);
            let in_rms = rms(&floor);
            {
                let mut planes = [floor.as_mut_slice()];
                lvl.process_planar(&mut planes);
            }
            let out_rms = rms(&floor);
            let gain_db = db(out_rms / in_rms);
            assert!(
                gain_db.abs() < 0.25,
                "-60 dBFS noise floor below gate must stay unboosted (gain={gain_db:.2} dB)"
            );
        }

        // 4. Sudden +6 dBFS transient stays cleanly below -0.5 dBFS ceiling.
        {
            let mut lvl = LoudnessLeveler::new(sr, 1).unwrap();
            let mut buf = vec![0.0f32; 4096];
            // Ramp up a quiet tail then hit with +6 dBFS (amplitude 2.0) whistle burst.
            for (i, s) in buf[..2048].iter_mut().enumerate() {
                *s = 0.03 * (TAU * 1000.0 * i as f64 / f64::from(sr)).sin() as f32;
            }
            for (i, s) in buf[2048..].iter_mut().enumerate() {
                *s = 2.0 * (TAU * 2500.0 * i as f64 / f64::from(sr)).sin() as f32;
            }
            let mut planes = [buf.as_mut_slice()];
            lvl.process_planar(&mut planes);
            let max_peak = buf.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            let ceiling_minus_0_5_db = 10.0_f32.powf(-0.5 / 20.0);
            assert!(
                max_peak < ceiling_minus_0_5_db,
                "transient peak {max_peak:.4} exceeded -0.5 dBFS ({ceiling_minus_0_5_db:.4})"
            );
        }

        // 5. Stereo L/R ratio preserved identically across leveling and peak limiting.
        {
            let mut lvl = LoudnessLeveler::new(sr, 2).unwrap();
            let mut left = sine_wave(1_000.0, 0.08, sr, sr as usize);
            let mut right = sine_wave(1_000.0, 0.04, sr, sr as usize);
            // Add a loud stereo transient that engages the soft-knee limiter.
            for i in 24_000..25_000 {
                let s = (TAU * 2000.0 * i as f64 / f64::from(sr)).sin() as f32;
                left[i] = 1.6 * s;
                right[i] = 0.8 * s;
            }
            let mut planes = [left.as_mut_slice(), right.as_mut_slice()];
            lvl.process_planar(&mut planes);
            for i in 0..left.len() {
                if right[i].abs() > 1e-4 {
                    let ratio = left[i] / right[i];
                    assert!(
                        (ratio - 2.0).abs() < 1e-4,
                        "stereo L/R balance shifted at sample {i}: ratio={ratio}"
                    );
                }
            }
        }
    }

    #[test]
    fn non_finite_inputs_are_sanitized_without_poisoning_subsequent_frames() {
        let sr = 48_000;
        let mut proc = AudioCleanupProcessor::new(AudioCleanupConfig::standard(), sr, 2).unwrap();

        let mut bad_l = vec![0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 0.0];
        let mut bad_r = vec![f32::NAN, 0.2, -0.2, f32::INFINITY, f32::NEG_INFINITY, 0.1];
        {
            let mut planes = [bad_l.as_mut_slice(), bad_r.as_mut_slice()];
            proc.process_planar(&mut planes);
        }
        assert!(bad_l.iter().all(|s| s.is_finite()));
        assert!(bad_r.iter().all(|s| s.is_finite()));

        // Subsequent clean frames must remain finite and well-behaved.
        let mut clean_l = sine_wave(1_000.0, 0.1, sr, 4096);
        let mut clean_r = sine_wave(1_000.0, 0.1, sr, 4096);
        {
            let mut planes = [clean_l.as_mut_slice(), clean_r.as_mut_slice()];
            proc.process_planar(&mut planes);
        }
        assert!(clean_l.iter().all(|s| s.is_finite()));
        assert!(clean_r.iter().all(|s| s.is_finite()));
        assert!(rms(&clean_l[1024..]) > 0.05);
    }

    #[test]
    fn processor_applies_highpass_before_leveler_so_wind_does_not_pump_speech() {
        let sr = 48_000;
        let len = (sr as usize) * 2;
        // Strong 25 Hz wind rumble (0.6) + quiet 1 kHz speech-band tone (0.04).
        let wind = sine_wave(25.0, 0.6, sr, len);
        let speech = sine_wave(1_000.0, 0.04, sr, len);
        let mut mixed: Vec<f32> = wind.iter().zip(&speech).map(|(w, s)| w + s).collect();

        let mut proc = AudioCleanupProcessor::new(AudioCleanupConfig::standard(), sr, 1).unwrap();
        let mut planes = [mixed.as_mut_slice()];
        proc.process_planar(&mut planes);

        // Measure 1 kHz component via DFT correlation on steady-state second half:
        // because HPF stripped the 25 Hz wind first, the leveler boosted the 1 kHz tone!
        let tail = &mixed[len / 2..];
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (i, &s) in tail.iter().enumerate() {
            let phase = TAU * 1_000.0 * (i + len / 2) as f64 / f64::from(sr);
            re += f64::from(s) * phase.cos();
            im += f64::from(s) * phase.sin();
        }
        let tone_amp = 2.0 * (re * re + im * im).sqrt() / tail.len() as f64;
        assert!(
            tone_amp > 0.10,
            "expected leveler to boost 1 kHz tone after HPF strips wind, got amp={tone_amp:.4}"
        );
    }

    #[test]
    fn commentary_mixer_validates_parameters() {
        assert!(CommentaryMixer::new(0.0, -10.0, 48_000).is_ok());
        assert!(CommentaryMixer::new(-24.0, -24.0, 48_000).is_ok());
        assert!(CommentaryMixer::new(24.0, 0.0, 48_000).is_ok());

        for bad_gain in [-24.1, 24.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                CommentaryMixer::new(bad_gain, -10.0, 48_000).is_err(),
                "gain {bad_gain} should be rejected"
            );
        }
        for bad_duck in [-24.1, 0.1, 3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                CommentaryMixer::new(0.0, bad_duck, 48_000).is_err(),
                "ducking {bad_duck} should be rejected"
            );
        }
        assert!(CommentaryMixer::new(0.0, -10.0, 0).is_err());
    }

    #[test]
    fn commentary_mixer_passes_bed_at_unity_when_commentary_silent() {
        let sr = 48_000;
        let len = sr as usize;
        let mut mixer = CommentaryMixer::new(0.0, -12.0, sr).unwrap();
        let input = sine_wave(440.0, 0.25, sr, len);
        let mut bed = input.clone();
        let silence = vec![0.0f32; len];
        {
            let mut bed_planes = [bed.as_mut_slice()];
            let comm_planes = [silence.as_slice()];
            mixer.mix_planar(&mut bed_planes, &comm_planes);
        }
        let gain_db = db(rms(&bed[len / 4..]) / rms(&input[len / 4..]));
        assert!(
            gain_db.abs() <= 0.2,
            "silent commentary must pass bed through at unity (±0.2 dB), got {gain_db:.3} dB"
        );
    }

    #[test]
    fn commentary_mixer_ducks_bed_under_active_commentary_and_recovers_on_pause() {
        let sr = 48_000;
        let active_len = sr as usize; // 1.0 s active commentary
        let pause_len = sr as usize; // 1.0 s silence recovery
        let total = active_len + pause_len;

        let mut mixer = CommentaryMixer::new(0.0, -12.0, sr).unwrap();
        let bed_orig = sine_wave(440.0, 0.20, sr, total);
        let mut bed = bed_orig.clone();

        // Commentary: -15 dBFS RMS 1 kHz tone for first 1.0 s, then silent for 1.0 s.
        let comm_rms = 10.0_f64.powf(-15.0 / 20.0);
        let comm_peak = (comm_rms * std::f64::consts::SQRT_2) as f32;
        let mut comm = sine_wave(1_000.0, comm_peak, sr, active_len);
        comm.resize(total, 0.0);

        {
            let mut bed_planes = [bed.as_mut_slice()];
            let comm_planes = [comm.as_slice()];
            mixer.mix_planar(&mut bed_planes, &comm_planes);
        }

        // Measure 440 Hz bed amplitude via DFT correlation during steady-state active commentary (0.4..0.9 s).
        let measure_freq = |slice: &[f32], offset: usize, freq_hz: f64| -> f64 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (i, &s) in slice.iter().enumerate() {
                let phase = TAU * freq_hz * (i + offset) as f64 / f64::from(sr);
                re += f64::from(s) * phase.cos();
                im += f64::from(s) * phase.sin();
            }
            2.0 * (re * re + im * im).sqrt() / slice.len() as f64
        };

        let active_start = (0.4 * f64::from(sr)) as usize;
        let active_end = (0.9 * f64::from(sr)) as usize;
        let ducked_bed_amp = measure_freq(&bed[active_start..active_end], active_start, 440.0);
        let duck_db = db(ducked_bed_amp / 0.20);
        assert!(
            (-12.5..=-10.0).contains(&duck_db),
            "expected bed attenuated by ~10-12 dB under active commentary, got {duck_db:.2} dB"
        );

        // Commentary stopped at t = 1.0 s; by t = 1.5 s (0.5 s later) bed should recover near 1.0x.
        let rec_start = (1.5 * f64::from(sr)) as usize;
        let rec_end = (1.75 * f64::from(sr)) as usize;
        let recovered_amp = measure_freq(&bed[rec_start..rec_end], rec_start, 440.0);
        let rec_db = db(recovered_amp / 0.20);
        assert!(
            rec_db > -1.0 && rec_db < 0.2,
            "expected bed to recover near 0 dB within ~0.5 s, got {rec_db:.2} dB"
        );
    }

    #[test]
    fn commentary_mixer_limits_hot_sum_sanitizes_non_finite_and_preserves_stereo_balance() {
        let sr = 48_000;
        let len = 8192;
        let mut mixer = CommentaryMixer::new(6.0, 0.0, sr).unwrap();

        // Hot bed (0.7 / 0.35) + hot commentary (0.7 / 0.35 with +6 dB gain) -> linked limiter keeps <= 0.92
        // and preserves exact 2:1 stereo L/R balance.
        let mut bed_l = sine_wave(440.0, 0.7, sr, len);
        let mut bed_r = sine_wave(440.0, 0.35, sr, len);
        let comm_l = sine_wave(1_000.0, 0.7, sr, len);
        let comm_r = sine_wave(1_000.0, 0.35, sr, len);

        {
            let mut bed_planes = [bed_l.as_mut_slice(), bed_r.as_mut_slice()];
            let comm_planes = [comm_l.as_slice(), comm_r.as_slice()];
            mixer.mix_planar(&mut bed_planes, &comm_planes);
        }

        let peak_l = bed_l.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        let peak_r = bed_r.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(
            peak_l <= 0.92 && peak_r <= 0.92,
            "soft limiter must keep |sample| <= 0.92, got L={peak_l:.4}, R={peak_r:.4}"
        );
        for i in 0..len {
            if bed_r[i].abs() > 1e-4 {
                let ratio = bed_l[i] / bed_r[i];
                assert!(
                    (ratio - 2.0).abs() < 1e-4,
                    "stereo L/R balance shifted at sample {i}: ratio={ratio}"
                );
            }
        }

        // Non-finite samples in both bed and commentary are sanitized without poisoning subsequent frames.
        let mut bad_bed = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.2];
        let bad_comm = vec![f32::INFINITY, f32::NAN, 0.1, f32::NEG_INFINITY];
        {
            let mut bed_planes = [bad_bed.as_mut_slice()];
            let comm_planes = [bad_comm.as_slice()];
            mixer.mix_planar(&mut bed_planes, &comm_planes);
        }
        assert!(bad_bed.iter().all(|s| s.is_finite()));

        mixer.reset();
        let mut clean_bed = sine_wave(440.0, 0.2, sr, 2048);
        let clean_comm = vec![0.0f32; 2048];
        {
            let mut bed_planes = [clean_bed.as_mut_slice()];
            let comm_planes = [clean_comm.as_slice()];
            mixer.mix_planar(&mut bed_planes, &comm_planes);
        }
        assert!(clean_bed.iter().all(|s| s.is_finite()));
        assert!(rms(&clean_bed[512..]) > 0.1);
    }

    #[test]
    fn biquad_highpass_and_cleanup_stay_finite_on_extreme_f32_inputs() {
        let sr = 48_000;
        let mut hpf = BiquadHighPass::new(120.0, sr, 1).unwrap();
        let mut extreme: Vec<f32> = (0..64)
            .map(|i| if i % 2 == 0 { f32::MAX } else { -f32::MAX })
            .collect();
        {
            let mut planes = [extreme.as_mut_slice()];
            hpf.process_planar(&mut planes);
        }
        assert!(
            extreme.iter().all(|s| s.is_finite()),
            "BiquadHighPass must never emit +/-Inf on extreme finite inputs"
        );

        let mut proc = AudioCleanupProcessor::new(AudioCleanupConfig::standard(), sr, 2).unwrap();
        let mut left: Vec<f32> = (0..64)
            .map(|i| if i % 2 == 0 { f32::MAX } else { -f32::MAX })
            .collect();
        let mut right: Vec<f32> = (0..64)
            .map(|i| if i % 2 == 0 { -f32::MAX } else { f32::MAX })
            .collect();
        {
            let mut planes = [left.as_mut_slice(), right.as_mut_slice()];
            proc.process_planar(&mut planes);
        }
        assert!(left.iter().all(|s| s.is_finite()));
        assert!(right.iter().all(|s| s.is_finite()));

        // Subsequent normal audio remains finite.
        let mut normal_l = sine_wave(1_000.0, 0.2, sr, 2048);
        let mut normal_r = sine_wave(1_000.0, 0.2, sr, 2048);
        {
            let mut planes = [normal_l.as_mut_slice(), normal_r.as_mut_slice()];
            proc.process_planar(&mut planes);
        }
        assert!(normal_l.iter().all(|s| s.is_finite()));
        assert!(normal_r.iter().all(|s| s.is_finite()));
    }
}
