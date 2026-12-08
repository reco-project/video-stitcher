//! IMU telemetry extraction for calibration.
//!
//! Uses the [`telemetry_parser`] crate to extract IMU data from video files
//! for gyroscope temporal synchronization and gravity-based rig tilt/roll.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Extracted IMU telemetry data from a video file.
#[derive(Debug, Clone)]
pub(crate) struct TelemetryData {
    /// Camera brand (e.g. "GoPro", "DJI").
    pub(crate) camera_type: String,
    /// Gyroscope samples (angular velocity in rad/s, timestamped).
    pub(crate) gyro: Vec<ImuSample>,
    /// Accelerometer samples (m/s^2, timestamped).
    pub(crate) accel: Vec<ImuSample>,
    /// Orientation quaternions [w, x, y, z] (DJI, GoPro CORI).
    pub(crate) quaternions: Vec<(f64, [f64; 4])>,
}

/// A single 3-axis IMU sample with timestamp.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ImuSample {
    /// Timestamp in seconds from video start.
    pub(crate) t: f64,
    /// X-axis value.
    pub(crate) x: f64,
    /// Y-axis value.
    pub(crate) y: f64,
    /// Z-axis value.
    pub(crate) z: f64,
}

impl ImuSample {
    /// Magnitude of the 3-axis vector.
    fn magnitude(&self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }
}

fn open_input(
    path: &Path,
    options: telemetry_parser::InputOptions,
) -> Result<telemetry_parser::Input, TelemetryError> {
    let filesize = std::fs::metadata(path)
        .map_err(|e| TelemetryError::Io(e.to_string()))?
        .len() as usize;
    let mut file = std::fs::File::open(path).map_err(|e| TelemetryError::Io(e.to_string()))?;
    telemetry_parser::Input::from_stream_with_options(
        &mut file,
        filesize,
        path,
        |_| {},
        Arc::new(AtomicBool::new(false)),
        options,
    )
    .map_err(|e| TelemetryError::Parse(e.to_string()))
}

/// Fast probe for whether the camera records native gyroscope data (not derived
/// from quaternions). Cameras with native gyro (GoPro, Insta360, Sony) produce
/// reliable IMU sync; cameras without (DJI) produce low-correlation derived
/// signals and fall back to audio sync.
pub(crate) fn has_native_gyro(path: &Path) -> bool {
    let options = telemetry_parser::InputOptions {
        probe_only: true,
        ..Default::default()
    };
    let Ok(input) = open_input(path, options) else {
        return false;
    };
    let raw_imu =
        telemetry_parser::util::normalized_imu_interpolated(&input, None).unwrap_or_default();
    raw_imu.iter().any(|s| s.gyro.is_some())
}

/// Extract telemetry data from a video file.
///
/// Auto-detects the camera type and extracts normalized IMU data
/// (scaling, unit conversion, orientation mapping, timestamp interpolation).
pub(crate) fn extract(path: &Path) -> Result<TelemetryData, TelemetryError> {
    let input = open_input(path, telemetry_parser::InputOptions::default())?;
    let camera_type = input.camera_type();

    let raw_imu =
        telemetry_parser::util::normalized_imu_interpolated(&input, None).unwrap_or_default();

    let mut gyro = Vec::with_capacity(raw_imu.len());
    let mut accel = Vec::with_capacity(raw_imu.len());

    for sample in &raw_imu {
        let t = sample.timestamp_ms / 1000.0;
        if let Some([x, y, z]) = sample.gyro {
            gyro.push(ImuSample {
                t,
                x: x.to_radians(),
                y: y.to_radians(),
                z: z.to_radians(),
            });
        }
        if let Some([x, y, z]) = sample.accl {
            accel.push(ImuSample { t, x, y, z });
        }
    }

    let mut quaternions: Vec<(f64, [f64; 4])> = Vec::new();
    if let Some(ref samples) = input.samples {
        use telemetry_parser::tags_impl::{GetWithType, GroupId, TagId, TimeQuaternion};

        for sample in samples {
            if let Some(ref tag_map) = sample.tag_map
                && let Some(arr) = tag_map
                    .get(&GroupId::Quaternion)
                    .and_then(|map| map.get_t(TagId::Data) as Option<&Vec<TimeQuaternion<f64>>>)
            {
                for v in arr {
                    quaternions.push((v.t, [v.v.w, v.v.x, v.v.y, v.v.z]));
                }
            }
        }
    }

    // If no raw gyro but quaternions are available, derive angular velocity
    // by finite-differencing the quaternion signal.
    if gyro.is_empty() && quaternions.len() >= 2 {
        quaternions.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        log::info!(
            "no raw gyro, deriving from {} quaternions",
            quaternions.len()
        );

        for i in 1..quaternions.len() {
            let dt = quaternions[i].0 - quaternions[i - 1].0;
            if dt <= 0.0 || dt > 1.0 {
                continue;
            }

            let [w0, x0, y0, z0] = quaternions[i - 1].1;
            let [w1, x1, y1, z1] = quaternions[i].1;

            let dx = -w1 * x0 + x1 * w0 - y1 * z0 + z1 * y0;
            let dy = -w1 * y0 + x1 * z0 + y1 * w0 - z1 * x0;
            let dz = -w1 * z0 - x1 * y0 + y1 * x0 + z1 * w0;

            let scale = 2.0 / dt;
            gyro.push(ImuSample {
                t: (quaternions[i - 1].0 + quaternions[i].0) / 2.0,
                x: dx * scale,
                y: dy * scale,
                z: dz * scale,
            });
        }
        log::info!("derived {} gyro samples from quaternions", gyro.len());
    }

    log::info!(
        "telemetry: {} - {} gyro, {} accel samples, {} quaternions",
        camera_type,
        gyro.len(),
        accel.len(),
        quaternions.len(),
    );

    Ok(TelemetryData {
        camera_type,
        gyro,
        accel,
        quaternions,
    })
}

/// Estimate temporal sync offset between two cameras using gyro
/// cross-correlation.
///
/// Resamples both gyro signals to a common rate, correlates their
/// magnitude signals, and returns the lag in seconds. A positive
/// return value means the right camera's recording started that many
/// seconds after the left camera (equivalently, the left camera
/// started earlier).
///
/// Returns `None` if either camera lacks gyro data.
pub(crate) fn estimate_sync_offset(left: &TelemetryData, right: &TelemetryData) -> Option<f64> {
    if left.gyro.len() < 100 || right.gyro.len() < 100 {
        log::warn!("insufficient gyro samples for sync estimation");
        return None;
    }

    // Compute magnitude signal for each camera
    let left_mag: Vec<(f64, f64)> = left.gyro.iter().map(|s| (s.t, s.magnitude())).collect();
    let right_mag: Vec<(f64, f64)> = right.gyro.iter().map(|s| (s.t, s.magnitude())).collect();

    // Resample both to 200 Hz on a common time range
    let sample_rate = 200.0;
    let left_duration = left_mag.last()?.0 - left_mag.first()?.0;
    let right_duration = right_mag.last()?.0 - right_mag.first()?.0;
    let duration = left_duration.min(right_duration).min(30.0); // cap at 30s for speed

    let n = (duration * sample_rate) as usize;
    if n < 100 {
        return None;
    }

    let left_resampled = resample_signal(&left_mag, left_mag.first()?.0, sample_rate, n);
    let right_resampled = resample_signal(&right_mag, right_mag.first()?.0, sample_rate, n);

    // Normalize signals (subtract mean, divide by std dev) for Pearson correlation.
    // Without normalization, small-magnitude signals (e.g. derived from quaternion
    // differentiation) produce near-zero correlation regardless of match quality.
    let left_norm = normalize_signal(&left_resampled);
    let right_norm = normalize_signal(&right_resampled);

    if left_norm.is_empty() || right_norm.is_empty() {
        log::warn!("gyro sync: constant signal, cannot correlate");
        return None;
    }

    // Cross-correlate with up to +/-5 second search window
    let max_lag = (5.0 * sample_rate) as i64;
    let max_lag = max_lag.min(n as i64 / 2);

    let mut best_corr = f64::NEG_INFINITY;
    let mut best_lag: i64 = 0;

    for lag in -max_lag..=max_lag {
        let mut sum = 0.0;
        let mut count = 0;
        for (i, &left_val) in left_norm.iter().enumerate() {
            let j = i as i64 + lag;
            if j >= 0 && (j as usize) < right_norm.len() {
                sum += left_val * right_norm[j as usize];
                count += 1;
            }
        }
        if count > 0 {
            let corr = sum / count as f64;
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
        }
    }

    // Pearson correlation: 1.0 = perfect match, 0.0 = no correlation.
    // Reject if the best match is weak (cameras too still, or bad data).
    if best_corr < 0.7 {
        log::warn!("gyro sync: correlation too low ({best_corr:.4}), rejecting offset");
        return None;
    }

    // Positive lag means right camera started earlier (negate to get seconds)
    let offset_secs = -(best_lag as f64 / sample_rate);
    log::info!("gyro sync: lag={best_lag} samples ({offset_secs:.3}s), correlation={best_corr:.4}");
    Some(offset_secs)
}

/// Compute the average gravity vector from accelerometer data.
///
/// Averages ~1 second of samples starting at `skip_secs` into the
/// recording. This allows skipping the camera setup period to measure
/// gravity when the rig is in its final position.
///
/// Returns `None` if no accelerometer data is available.
pub(crate) fn gravity_vector(data: &TelemetryData, skip_secs: f64) -> Option<[f64; 3]> {
    if data.accel.is_empty() {
        return None;
    }

    // Find the first sample at or after skip_secs, then average ~200 samples (~1s).
    let start_idx = if skip_secs > 0.0 {
        data.accel
            .iter()
            .position(|s| s.t >= skip_secs)
            .unwrap_or(0)
    } else {
        0
    };
    let end_idx = (start_idx + 200).min(data.accel.len());
    let samples = &data.accel[start_idx..end_idx];
    if samples.is_empty() {
        return None;
    }

    let n = samples.len() as f64;
    let mut gx = 0.0;
    let mut gy = 0.0;
    let mut gz = 0.0;
    for s in samples {
        gx += s.x;
        gy += s.y;
        gz += s.z;
    }

    let result = [gx / n, gy / n, gz / n];
    log::debug!(
        "gravity vector for {}: [{:.3}, {:.3}, {:.3}] (mag={:.3})",
        data.camera_type,
        result[0],
        result[1],
        result[2],
        (result[0] * result[0] + result[1] * result[1] + result[2] * result[2]).sqrt()
    );
    Some(result)
}

/// Compute the rig tilt angle from the average gravity vector.
///
/// The rig tilt is the angle between the gravity vector and the
/// camera's "down" axis, measured in the plane perpendicular to the
/// camera's optical axis. This is used to tilt the virtual camera's
/// reference frame in the renderer.
///
/// Returns the tilt angle in radians, or `None` if neither accelerometer
/// nor quaternion data is available.
pub(crate) fn rig_tilt(data: &TelemetryData, skip_secs: f64) -> Option<f64> {
    // Try accelerometer first (direct gravity measurement)
    if let Some(g) = gravity_vector(data, skip_secs) {
        // In the normalized IMU frame: X=down, Y=forward (optical axis), Z=right.
        // Rig tilt = forward lean of the camera from vertical.
        let tilt = g[1].atan2(g[0]);
        log::info!(
            "rig tilt (accel): {tilt:.4} rad ({:.1} deg)",
            tilt.to_degrees()
        );
        return Some(tilt);
    }

    // Fall back to quaternions (DJI cameras have orientation but no raw accel)
    if let Some(tilt) = rig_tilt_from_quaternions(data) {
        log::info!(
            "rig tilt (quaternion): {tilt:.4} rad ({:.1} deg)",
            tilt.to_degrees()
        );
        return Some(tilt);
    }

    None
}

/// Compute rig tilt from the average orientation quaternion.
///
/// Rotates the world gravity vector [0, -1, 0] into camera space using
/// the average quaternion, then computes tilt the same way as the
/// accelerometer path.
fn rig_tilt_from_quaternions(data: &TelemetryData) -> Option<f64> {
    if data.quaternions.len() < 10 {
        return None;
    }

    // Average the first 100 quaternions (camera should be stationary at start)
    let n = data.quaternions.len().min(100);
    let mut aw = 0.0;
    let mut ax = 0.0;
    let mut ay = 0.0;
    let mut az = 0.0;
    for &(_, [w, x, y, z]) in &data.quaternions[..n] {
        // Flip sign if dot product with first quat is negative (hemisphere consistency)
        let [w0, x0, y0, z0] = data.quaternions[0].1;
        let dot = w * w0 + x * x0 + y * y0 + z * z0;
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        aw += w * sign;
        ax += x * sign;
        ay += y * sign;
        az += z * sign;
    }
    let inv_n = 1.0 / n as f64;
    aw *= inv_n;
    ax *= inv_n;
    ay *= inv_n;
    az *= inv_n;

    // Normalize
    let len = (aw * aw + ax * ax + ay * ay + az * az).sqrt();
    if len < 1e-10 {
        return None;
    }
    let (w, x, y, z) = (aw / len, ax / len, ay / len, az / len);
    log::debug!("quaternion-based tilt: avg quat=[{w:.4}, {x:.4}, {y:.4}, {z:.4}] (n={n})");

    // Rotate world gravity [0, -1, 0] into camera frame: g_cam = q^-1 * [0,-1,0] * q
    // For unit quaternion q^-1 = conjugate [w, -x, -y, -z]
    let gx = -2.0 * (x * y - w * z);
    let gy = -(1.0 - 2.0 * (x * x + z * z));
    let gz = -2.0 * (y * z + w * x);
    log::debug!("gravity in camera frame: [{gx:.4}, {gy:.4}, {gz:.4}]");

    let tilt = gy.atan2(gx);
    Some(tilt)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Normalize a signal to zero mean, unit variance (for Pearson correlation).
/// Returns empty vec if the signal has zero variance (constant).
fn normalize_signal(signal: &[f64]) -> Vec<f64> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = signal.iter().sum::<f64>() / n as f64;
    let var = signal.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
    let std = var.sqrt();
    if std < 1e-15 {
        return Vec::new(); // constant signal
    }
    signal.iter().map(|&x| (x - mean) / std).collect()
}

/// Linearly resample a timestamped signal to a uniform sample rate.
fn resample_signal(signal: &[(f64, f64)], t_start: f64, rate: f64, n: usize) -> Vec<f64> {
    let mut result = Vec::with_capacity(n);
    let mut src_idx = 0;

    for i in 0..n {
        let t = t_start + i as f64 / rate;

        // Advance source index to bracket the target time
        while src_idx + 1 < signal.len() && signal[src_idx + 1].0 < t {
            src_idx += 1;
        }

        if src_idx + 1 >= signal.len() {
            result.push(signal.last().map_or(0.0, |s| s.1));
            continue;
        }

        // Linear interpolation
        let (t0, v0) = signal[src_idx];
        let (t1, v1) = signal[src_idx + 1];
        let dt = t1 - t0;
        if dt > 0.0 {
            let frac = (t - t0) / dt;
            result.push(v0 + frac * (v1 - v0));
        } else {
            result.push(v0);
        }
    }

    result
}

/// Errors from telemetry extraction.
#[derive(Debug, thiserror::Error)]
pub(crate) enum TelemetryError {
    /// File I/O error.
    #[error("telemetry I/O error: {0}")]
    Io(String),
    /// Unsupported or unparseable telemetry format.
    #[error("telemetry parse error: {0}")]
    Parse(String),
}
