//! IMU telemetry extraction for calibration.
//!
//! Uses [`telemetry_parser`] to extract raw accelerometer and native gyroscope
//! tracks for gravity-based rig leveling (`tilt`/`roll`) and audio-absent gyro
//! temporal synchronization fallback.

use nalgebra::{Matrix3, Vector3};
use realfft::RealFftPlanner;
#[cfg(feature = "io")]
use std::path::Path;
#[cfg(feature = "io")]
use std::sync::Arc;
#[cfg(feature = "io")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Maximum allowed disagreement between left and right gravity vectors rotated
/// into rig space (`R_rig2cam[i]^T * g_cam[i]`). Consumer MEMS accelerometers
/// exhibit ~2° PCB-to-lens tolerance per camera (~4° stereo), whereas unmapped
/// axes, inverted mounts, or tripod motion disagree by >30°.
pub(crate) const MAX_GRAVITY_DISAGREEMENT_DEG: f64 = 10.0;

/// Extracted IMU telemetry data from a video file.
#[derive(Debug, Clone)]
pub(crate) struct TelemetryData {
    /// Whether `gyro` came from a native hardware gyroscope.
    pub(crate) has_native_gyro: bool,
    /// Native gyroscope samples (angular velocity in rad/s, timestamped).
    pub(crate) gyro: Vec<ImuSample>,
    /// Accelerometer samples (m/s^2, timestamped).
    pub(crate) accel: Vec<ImuSample>,
    /// True when a `max_fraction < 1.0` cap stopped parsing before EOF.
    #[cfg(feature = "io")]
    pub(crate) truncated_by_cap: bool,
    /// Total metadata sample groups decoded by `telemetry_parser` during this scan.
    #[cfg(feature = "io")]
    pub(crate) parsed_samples: usize,
    /// Total timeline duration (seconds) covered by decoded metadata sample groups.
    #[cfg(feature = "io")]
    pub(crate) parsed_duration_secs: f64,
    /// True when the metadata stream emitted `GroupId::Quaternion` attitude groups
    /// (e.g., DJI / Xtra EIS-only streams that carry no hardware accelerometer or gyro).
    #[cfg(feature = "io")]
    pub(crate) has_quaternion: bool,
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
    fn magnitude(&self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }
}

/// Read buffer size for telemetry parsing so local disks and high-latency NAS/SMB mounts
/// coalesce small metadata reads instead of issuing thousands of tiny `read()` syscalls.
#[cfg(feature = "io")]
const TELEMETRY_READ_BUFFER_BYTES: usize = 256 * 1024;

/// Minimum interval between throttled telemetry scan progress heartbeats.
#[cfg(feature = "io")]
const TELEMETRY_PROGRESS_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);

/// Extract telemetry data from a video file (native gyro and raw accelerometer).
///
/// `max_fraction` caps how far into the file (`0.002..=1.0`) metadata tracks are scanned so
/// multi-hour match recordings only parse the initial window needed for gravity or gyro sync.
/// `on_progress` receives throttled, monotonically increasing scan percentages (`1..=99`) during
/// long scans.
#[cfg(feature = "io")]
pub(crate) fn extract(
    path: &Path,
    max_fraction: f64,
    interrupted: &AtomicBool,
    on_progress: &mut dyn FnMut(u8),
) -> Result<TelemetryData, TelemetryError> {
    if interrupted.load(Ordering::Relaxed) {
        return Err(TelemetryError::Cancelled);
    }
    let file = std::fs::File::open(path).map_err(|e| TelemetryError::Io(e.to_string()))?;
    let filesize = file
        .metadata()
        .map_err(|e| TelemetryError::Io(e.to_string()))?
        .len() as usize;
    extract_from_reader(file, filesize, path, max_fraction, interrupted, on_progress)
}

/// Seek-aware buffered reader for telemetry parsing.
///
/// Unlike `std::io::BufReader` (which discards its buffer on every `SeekFrom::Start` and
/// refills a full 256 KiB chunk on every random seek), this reader:
/// 1. Serves seeks that land inside the cached `[buf_start, buf_end)` window with zero I/O.
/// 2. Issues a direct unbuffered read on the first read after a non-contiguous seek outside
///    the cache, avoiding 32x-500x read amplification on strided MP4/MOV sample reads over
///    NAS/SMB (e.g., 0.5-8 KiB samples spaced 125 KiB to 5 MB apart).
/// 3. Activates 256 KiB buffered read-ahead once sequential reads continue, coalescing
///    contiguous container/log scans (e.g., GCSV or `moov` atom walks).
#[cfg(feature = "io")]
struct SeekAwareBufReader<R> {
    inner: R,
    buf: Vec<u8>,
    buf_start: u64,
    buf_len: usize,
    pos: u64,
    just_jumped: bool,
    inner_pos: Option<u64>,
}

#[cfg(feature = "io")]
impl<R> SeekAwareBufReader<R> {
    fn with_capacity(capacity: usize, inner: R) -> Self {
        Self {
            inner,
            buf: vec![0u8; capacity.max(1)],
            buf_start: 0,
            buf_len: 0,
            pos: 0,
            just_jumped: false,
            inner_pos: Some(0),
        }
    }

    fn contains(&self, offset: u64) -> bool {
        self.buf_len > 0
            && offset >= self.buf_start
            && offset < self.buf_start.saturating_add(self.buf_len as u64)
    }
}

#[cfg(feature = "io")]
impl<R: std::io::Read + std::io::Seek> SeekAwareBufReader<R> {
    fn sync_inner(&mut self) -> std::io::Result<()> {
        if self.inner_pos != Some(self.pos) {
            let actual = self.inner.seek(std::io::SeekFrom::Start(self.pos))?;
            self.inner_pos = Some(actual);
            self.pos = actual;
        }
        Ok(())
    }
}

#[cfg(feature = "io")]
impl<R: std::io::Read + std::io::Seek> std::io::Read for SeekAwareBufReader<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.contains(self.pos) {
            let offset = (self.pos - self.buf_start) as usize;
            let n = (self.buf_len - offset).min(out.len());
            out[..n].copy_from_slice(&self.buf[offset..offset + n]);
            self.pos += n as u64;
            self.just_jumped = false;
            return Ok(n);
        }
        self.sync_inner()?;
        if self.just_jumped || out.len() >= self.buf.len() {
            let n = self.inner.read(out)?;
            self.pos += n as u64;
            self.inner_pos = Some(self.pos);
            self.just_jumped = false;
            return Ok(n);
        }
        let n = self.inner.read(&mut self.buf)?;
        self.buf_start = self.pos;
        self.buf_len = n;
        self.inner_pos = Some(self.pos + n as u64);
        let copy = n.min(out.len());
        out[..copy].copy_from_slice(&self.buf[..copy]);
        self.pos += copy as u64;
        Ok(copy)
    }
}

#[cfg(feature = "io")]
impl<R: std::io::Seek> std::io::Seek for SeekAwareBufReader<R> {
    fn seek(&mut self, style: std::io::SeekFrom) -> std::io::Result<u64> {
        let target = match style {
            std::io::SeekFrom::Start(p) => p,
            std::io::SeekFrom::Current(delta) => {
                self.pos.checked_add_signed(delta).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "invalid seek to a negative or overflowing position",
                    )
                })?
            }
            std::io::SeekFrom::End(delta) => {
                let actual = self.inner.seek(std::io::SeekFrom::End(delta))?;
                self.inner_pos = Some(actual);
                if !self.contains(actual) && actual != self.pos {
                    self.just_jumped = true;
                }
                self.pos = actual;
                return Ok(actual);
            }
        };
        if target == self.pos {
            return Ok(self.pos);
        }
        if !self.contains(target) {
            self.just_jumped = true;
        }
        self.pos = target;
        Ok(target)
    }
}

/// Extract telemetry data from any seekable reader wrapped in a 256 KiB [`SeekAwareBufReader`].
#[cfg(feature = "io")]
fn extract_from_reader<R: std::io::Read + std::io::Seek>(
    reader: R,
    filesize: usize,
    path: &Path,
    max_fraction: f64,
    interrupted: &AtomicBool,
    on_progress: &mut dyn FnMut(u8),
) -> Result<TelemetryData, TelemetryError> {
    if interrupted.load(Ordering::Relaxed) {
        return Err(TelemetryError::Cancelled);
    }
    let mut buffered = SeekAwareBufReader::with_capacity(TELEMETRY_READ_BUFFER_BYTES, reader);
    let cancel = Arc::new(AtomicBool::new(interrupted.load(Ordering::Relaxed)));
    let cancel_cb = Arc::clone(&cancel);
    let stop_at = if max_fraction.is_finite() {
        max_fraction.clamp(0.002, 1.0)
    } else {
        1.0
    };
    // Trailer-based formats (e.g. Insta360) seek to EOF first, emitting progress >= 0.5
    // on the initial callback; leave them uncapped. For regular MP4/MOV tracks (including
    // faststart files whose `moov` atom sits before `mdat`), measure the scan span relative
    // to the first sample's file position so `stop_at` never trips on sample 0 alone.
    const UNSET_PROGRESS_BITS: u64 = u64::MAX;
    let first_progress_bits = AtomicU64::new(UNSET_PROGRESS_BITS);
    let trailer_format = AtomicBool::new(false);
    let truncated_by_cap = Arc::new(AtomicBool::new(false));
    let truncated_cb = Arc::clone(&truncated_by_cap);
    let progress_state = std::cell::RefCell::new((on_progress, std::time::Instant::now(), 0u8));
    let input = telemetry_parser::Input::from_stream_with_options(
        &mut buffered,
        filesize,
        path,
        move |progress| {
            if interrupted.load(Ordering::Relaxed) {
                cancel_cb.store(true, Ordering::Relaxed);
                return;
            }
            if !progress.is_finite() {
                return;
            }
            let clamped_progress = progress.clamp(0.0, 1.0);
            let mut first_bits = first_progress_bits.load(Ordering::Relaxed);
            if first_bits == UNSET_PROGRESS_BITS {
                let candidate = clamped_progress.to_bits();
                if first_progress_bits
                    .compare_exchange(
                        UNSET_PROGRESS_BITS,
                        candidate,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    if clamped_progress >= 0.5 {
                        trailer_format.store(true, Ordering::Relaxed);
                    }
                    first_bits = candidate;
                } else {
                    first_bits = first_progress_bits.load(Ordering::Relaxed);
                }
            }
            let is_trailer = trailer_format.load(Ordering::Relaxed);
            let first_progress = f64::from_bits(first_bits);
            let effective_stop = (first_progress + stop_at).min(1.0);
            if stop_at < 1.0
                && !is_trailer
                && effective_stop < 1.0
                && clamped_progress >= effective_stop
            {
                truncated_cb.store(true, Ordering::Relaxed);
                cancel_cb.store(true, Ordering::Relaxed);
                return;
            }
            if !is_trailer && clamped_progress > first_progress {
                let span = (effective_stop - first_progress).max(1e-6);
                let normalized = ((clamped_progress - first_progress) / span).clamp(0.0, 0.99);
                let pct = (normalized * 100.0).floor() as u8;
                if let Ok(mut state) = progress_state.try_borrow_mut() {
                    let (ref mut cb, ref mut last_emit, ref mut last_pct) = *state;
                    if pct > *last_pct && last_emit.elapsed() >= TELEMETRY_PROGRESS_INTERVAL {
                        *last_pct = pct;
                        *last_emit = std::time::Instant::now();
                        cb(pct);
                        if interrupted.load(Ordering::Relaxed) {
                            cancel_cb.store(true, Ordering::Relaxed);
                        }
                    }
                }
            }
        },
        cancel,
        telemetry_parser::InputOptions::default(),
    )
    .map_err(|e| {
        if interrupted.load(Ordering::Relaxed) {
            TelemetryError::Cancelled
        } else {
            TelemetryError::Parse(e.to_string())
        }
    })?;
    if interrupted.load(Ordering::Relaxed) {
        return Err(TelemetryError::Cancelled);
    }
    let camera_type = input.camera_type();
    let mut data = extract_from_input(&input);
    data.truncated_by_cap = truncated_by_cap.load(Ordering::Relaxed);

    log::info!(
        "telemetry: {} - {} native gyro, {} accel ({} metadata groups, {:.1}s, capped={})",
        camera_type,
        data.gyro.len(),
        data.accel.len(),
        data.parsed_samples,
        data.parsed_duration_secs,
        data.truncated_by_cap,
    );

    Ok(data)
}

/// Extract gyro and accelerometer tracks from a parsed [`telemetry_parser::Input`].
///
/// Uses `normalized_imu_interpolated` when gyroscope timestamps exist, and reads
/// `GroupId::Accelerometer` directly when gyro is absent so accelerometer-only
/// telemetry still yields gravity vectors for rig leveling.
#[cfg(feature = "io")]
fn extract_from_input(input: &telemetry_parser::Input) -> TelemetryData {
    let raw_imu =
        telemetry_parser::util::normalized_imu_interpolated(input, None).unwrap_or_default();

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

    if accel.is_empty()
        && let Some(samples) = input.samples.as_deref()
    {
        accel = extract_accel_from_samples(samples, input.has_accurate_timestamps(), |io| {
            input.normalize_imu_orientation(io)
        });
    }

    let (parsed_samples, parsed_duration_secs, has_quaternion) =
        input.samples.as_deref().map_or((0, 0.0, false), |s| {
            let dur_ms: f64 = s
                .iter()
                .map(|info| {
                    if info.duration_ms.is_finite() {
                        info.duration_ms.max(0.0)
                    } else {
                        0.0
                    }
                })
                .sum();
            let span_ms = match (s.first(), s.last()) {
                (Some(a), Some(b)) if a.timestamp_ms.is_finite() && b.timestamp_ms.is_finite() => {
                    (b.timestamp_ms - a.timestamp_ms).max(0.0)
                }
                _ => 0.0,
            };
            let has_quat = s.iter().any(|info| {
                info.tag_map.as_ref().is_some_and(|m| {
                    m.contains_key(&telemetry_parser::tags_impl::GroupId::Quaternion)
                })
            });
            (s.len(), dur_ms.max(span_ms) / 1000.0, has_quat)
        });
    let has_native_gyro = !gyro.is_empty();
    TelemetryData {
        has_native_gyro,
        gyro,
        accel,
        truncated_by_cap: false,
        parsed_samples,
        parsed_duration_secs,
        has_quaternion,
    }
}

/// Read raw `GroupId::Accelerometer` observations directly from `SampleInfo` groups
/// with the same scale, unit (`g -> m/s^2`), and axis-orientation normalization as
/// `telemetry_parser::util::normalized_imu_interpolated`.
#[cfg(feature = "io")]
fn extract_accel_from_samples(
    samples: &[telemetry_parser::util::SampleInfo],
    accurate_ts: bool,
    mut normalize_orientation: impl FnMut(String) -> String,
) -> Vec<ImuSample> {
    use telemetry_parser::tags_impl::{GetWithType, GroupId, TagId, TagValue};

    let mut total_untimed = 0usize;
    let mut total_duration_ms = 0.0_f64;
    for info in samples {
        total_duration_ms += info.duration_ms;
        let Some(grouped) = info.tag_map.as_ref() else {
            continue;
        };
        if let Some(map) = grouped.get(&GroupId::Accelerometer)
            && let Some(taginfo) = map.get(&TagId::Data)
        {
            match &taginfo.value {
                TagValue::Vec_Vector3_i16(arr) => total_untimed += arr.get().len(),
                TagValue::Vec_Vector3_f32(arr) => total_untimed += arr.get().len(),
                _ => {}
            }
        }
    }
    let avg_step_ms = if total_untimed > 0 && total_duration_ms > 0.0 {
        total_duration_ms / total_untimed as f64
    } else {
        0.0
    };

    let mut accel = Vec::new();
    let mut running_ms = 0.0_f64;
    let mut first_timed_ms: Option<f64> = None;

    for info in samples {
        let Some(grouped) = info.tag_map.as_ref() else {
            continue;
        };
        let Some(map) = grouped.get(&GroupId::Accelerometer) else {
            continue;
        };
        let raw2unit = match map.get(&TagId::Scale).map(|t| &t.value) {
            Some(TagValue::i16(v)) => f64::from(*v.get()),
            Some(TagValue::f32(v)) => f64::from(*v.get()),
            Some(TagValue::f64(v)) => *v.get(),
            _ => 1.0,
        };
        let unit_scale = match map.get_t(TagId::Unit) as Option<&String> {
            Some(u) if u == "g" => 9.80665,
            _ => 1.0,
        };
        let raw_io = match map.get_t(TagId::Orientation) as Option<&String> {
            Some(v) if v.len() == 3 => v.clone(),
            _ => "XYZ".into(),
        };
        let norm_io = normalize_orientation(raw_io);
        let io = norm_io.as_bytes();
        let Some(taginfo) = map.get(&TagId::Data) else {
            continue;
        };
        match &taginfo.value {
            TagValue::Vec_Vector3_i16(arr) => {
                let items = arr.get();
                let step = if avg_step_ms > 0.0 {
                    avg_step_ms
                } else if !items.is_empty() && info.duration_ms > 0.0 {
                    info.duration_ms / items.len() as f64
                } else {
                    0.0
                };
                for v in items {
                    let itm = v.clone().into_scaled(&raw2unit, &unit_scale).orient(io);
                    accel.push(ImuSample {
                        t: running_ms / 1000.0,
                        x: itm.x,
                        y: itm.y,
                        z: itm.z,
                    });
                    running_ms += step;
                }
            }
            TagValue::Vec_Vector3_f32(arr) => {
                let items = arr.get();
                let step = if avg_step_ms > 0.0 {
                    avg_step_ms
                } else if !items.is_empty() && info.duration_ms > 0.0 {
                    info.duration_ms / items.len() as f64
                } else {
                    0.0
                };
                for v in items {
                    let itm = v.clone().into_scaled(&raw2unit, &unit_scale).orient(io);
                    accel.push(ImuSample {
                        t: running_ms / 1000.0,
                        x: itm.x,
                        y: itm.y,
                        z: itm.z,
                    });
                    running_ms += step;
                }
            }
            TagValue::Vec_TimeVector3_f64(arr) => {
                for v in arr.get() {
                    let mut ts_ms = v.t * 1000.0;
                    if !accurate_ts {
                        let base = *first_timed_ms.get_or_insert(ts_ms);
                        ts_ms -= base;
                    }
                    let itm = v.clone().into_scaled(&raw2unit, &unit_scale).orient(io);
                    accel.push(ImuSample {
                        t: ts_ms / 1000.0,
                        x: itm.x,
                        y: itm.y,
                        z: itm.z,
                    });
                }
            }
            _ => {}
        }
    }

    accel
}

/// Estimate temporal sync offset between two cameras using FFT cross-correlation
/// on native gyroscope magnitudes (audio-absent fallback).
///
/// Positive return value means right camera started after left (`right_frame - left_frame = (-off * fps).round()`).
pub(crate) fn estimate_sync_offset(left: &TelemetryData, right: &TelemetryData) -> Option<f64> {
    if !left.has_native_gyro
        || !right.has_native_gyro
        || left.gyro.len() < 100
        || right.gyro.len() < 100
    {
        return None;
    }

    let left_mag: Vec<(f64, f64)> = left.gyro.iter().map(|s| (s.t, s.magnitude())).collect();
    let right_mag: Vec<(f64, f64)> = right.gyro.iter().map(|s| (s.t, s.magnitude())).collect();

    let sample_rate = 200.0;
    let left_duration = left_mag.last()?.0 - left_mag.first()?.0;
    let right_duration = right_mag.last()?.0 - right_mag.first()?.0;
    let duration = left_duration.min(right_duration).min(30.0);

    let n = (duration * sample_rate) as usize;
    if n < 100 {
        return None;
    }

    let left_t0 = left_mag.first()?.0;
    let right_t0 = right_mag.first()?.0;
    let left_norm = detrend_and_normalize(&resample_signal(&left_mag, left_t0, sample_rate, n));
    let right_norm = detrend_and_normalize(&resample_signal(&right_mag, right_t0, sample_rate, n));
    let m_len = left_norm.len();
    if m_len < 100 || right_norm.len() != m_len {
        log::warn!("gyro sync: constant or pure-trend signal, cannot correlate");
        return None;
    }

    let fft_len = (2 * m_len - 1).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(fft_len);
    let ifft = planner.plan_fft_inverse(fft_len);

    let mut l_buf = vec![0.0_f64; fft_len];
    l_buf[..m_len].copy_from_slice(&left_norm);
    let mut l_spec = fft.make_output_vec();
    fft.process(&mut l_buf, &mut l_spec).ok()?;

    let mut r_buf = vec![0.0_f64; fft_len];
    r_buf[..m_len].copy_from_slice(&right_norm);
    let mut r_spec = fft.make_output_vec();
    fft.process(&mut r_buf, &mut r_spec).ok()?;

    // Cross-correlation sum_i left[i] * right[i + lag] => R * conj(L) peak at +lag.
    for (r, l) in r_spec.iter_mut().zip(&l_spec) {
        let (rr, ri) = (r.re, r.im);
        r.re = rr * l.re + ri * l.im;
        r.im = ri * l.re - rr * l.im;
    }
    let mut corr = ifft.make_output_vec();
    ifft.process(&mut r_spec, &mut corr).ok()?;

    // Prefix sums for exact O(1) per-lag Pearson normalization over the actual
    // overlapping sample window.
    let mut pref_l = vec![0.0_f64; m_len + 1];
    let mut pref_l2 = vec![0.0_f64; m_len + 1];
    let mut pref_r = vec![0.0_f64; m_len + 1];
    let mut pref_r2 = vec![0.0_f64; m_len + 1];
    for i in 0..m_len {
        pref_l[i + 1] = pref_l[i] + left_norm[i];
        pref_l2[i + 1] = pref_l2[i] + left_norm[i] * left_norm[i];
        pref_r[i + 1] = pref_r[i] + right_norm[i];
        pref_r2[i + 1] = pref_r2[i] + right_norm[i] * right_norm[i];
    }

    let max_lag = ((5.0 * sample_rate) as i64).min(m_len as i64 / 2);
    let min_overlap = ((0.5 * sample_rate) as usize).min(m_len / 2).max(16);
    let lag_span = (2 * max_lag + 1) as usize;
    let mut pearson = vec![0.0_f64; lag_span];
    let inv_fft = 1.0 / fft_len as f64;
    let mut best_corr = f64::NEG_INFINITY;
    let mut best_lag = 0_i64;

    for (slot, lag) in (-max_lag..=max_lag).enumerate() {
        let abs_lag = lag.unsigned_abs() as usize;
        let overlap = m_len - abs_lag;
        if overlap < min_overlap {
            continue;
        }
        let (l0, r0) = if lag >= 0 { (0, abs_lag) } else { (abs_lag, 0) };
        let m = overlap as f64;
        let sl = pref_l[l0 + overlap] - pref_l[l0];
        let sl2 = pref_l2[l0 + overlap] - pref_l2[l0];
        let sr = pref_r[r0 + overlap] - pref_r[r0];
        let sr2 = pref_r2[r0 + overlap] - pref_r2[r0];
        let var_l = (sl2 - (sl * sl) / m).max(0.0);
        let var_r = (sr2 - (sr * sr) / m).max(0.0);
        if var_l <= 1e-12 * m || var_r <= 1e-12 * m {
            continue;
        }
        let idx = lag.rem_euclid(fft_len as i64) as usize;
        let dot = corr[idx] * inv_fft;
        let cov = dot - (sl * sr) / m;
        let val = (cov / (var_l * var_r).sqrt()).clamp(-1.0, 1.0);
        pearson[slot] = val;
        if val > best_corr {
            best_corr = val;
            best_lag = lag;
        }
    }

    if !best_corr.is_finite() || best_corr < 0.7 {
        log::warn!("gyro sync: correlation too low ({best_corr:.4}), rejecting offset");
        return None;
    }

    // Reject periodic, flat, or poorly localized correlation surfaces by taking
    // the stronger of:
    // 1. Any competing peak beyond the first trough on either side (catches fast
    //    periodic ripples even inside the localization exclusion zone).
    // 2. The unconditional maximum correlation outside a fixed localization zone
    //    around `best_lag` (catches broad/flat plateaus that never dip by 0.02).
    const MAX_GYRO_COMPETING_RATIO: f64 = 0.85;
    const MIN_GYRO_PEAK_MARGIN: f64 = 0.12;
    const VALLEY_RISE_EPS: f64 = 0.02;
    const LOCALIZATION_EXCLUSION_SECS: f64 = 0.5;
    let best_slot = (best_lag + max_lag) as usize;
    let exclusion_lags = ((LOCALIZATION_EXCLUSION_SECS * sample_rate) as usize)
        .min((max_lag as usize) / 2)
        .max(1);
    let mut competing = 0.0_f64;

    let mut min_left = best_corr;
    let mut left_past_lobe = false;
    for slot in (0..best_slot).rev() {
        let v = pearson[slot];
        if !left_past_lobe {
            if v < min_left {
                min_left = v;
            } else if v > min_left + VALLEY_RISE_EPS {
                left_past_lobe = true;
            }
        }
        if (left_past_lobe || best_slot - slot >= exclusion_lags) && v > competing {
            competing = v;
        }
    }
    let mut min_right = best_corr;
    let mut right_past_lobe = false;
    for (offset, &v) in pearson[(best_slot + 1)..].iter().enumerate() {
        let dist = offset + 1;
        if !right_past_lobe {
            if v < min_right {
                min_right = v;
            } else if v > min_right + VALLEY_RISE_EPS {
                right_past_lobe = true;
            }
        }
        if (right_past_lobe || dist >= exclusion_lags) && v > competing {
            competing = v;
        }
    }
    if competing >= MAX_GYRO_COMPETING_RATIO * best_corr
        || (best_corr - competing) < MIN_GYRO_PEAK_MARGIN
    {
        log::warn!(
            "gyro sync: ambiguous/periodic/flat correlation (best={best_corr:.4}, competing={competing:.4}), rejecting offset"
        );
        return None;
    }

    // Parabolic sub-sample peak refinement when interior to search bounds.
    let delta = if best_slot > 0 && best_slot + 1 < lag_span {
        let prev = pearson[best_slot - 1];
        let next = pearson[best_slot + 1];
        let denom = prev - 2.0 * best_corr + next;
        if denom < -1e-12 {
            (0.5 * (prev - next) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let offset_secs = -((best_lag as f64 + delta) / sample_rate) - (right_t0 - left_t0);
    log::info!(
        "gyro sync (FFT): lag={:.2} samples, dt0={:.3}s ({offset_secs:.3}s), correlation={best_corr:.4}, competing={competing:.4}",
        best_lag as f64 + delta,
        right_t0 - left_t0
    );
    Some(offset_secs)
}

/// Average ~1 second of accelerometer samples starting at `skip_secs`.
pub(crate) fn gravity_vector(data: &TelemetryData, skip_secs: f64) -> Option<[f64; 3]> {
    if data.accel.is_empty() {
        return None;
    }
    let start_idx = if skip_secs > 0.0 {
        data.accel.iter().position(|s| s.t >= skip_secs)?
    } else {
        0
    };
    let end_idx = (start_idx + 200).min(data.accel.len());
    let samples = &data.accel[start_idx..end_idx];
    if samples.is_empty() {
        return None;
    }
    let n = samples.len() as f64;
    let (mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0);
    for s in samples {
        gx += s.x;
        gy += s.y;
        gz += s.z;
    }
    Some([gx / n, gy / n, gz / n])
}

/// Compute the average unit gravity vector from raw accelerometer samples in Reco's
/// camera optical frame (`+X` right, `+Y` up, `-Z` forward; world gravity is `(0, -1, 0)`).
///
/// `telemetry_parser`'s normalized IMU frame uses `X=+up, Y=+left, Z=+backward`,
/// mapping directly to `g_cam = (+Y, -X, -Z)`. Cameras without a raw accelerometer
/// track (such as DJI EIS-only quaternion streams) return `None` rather than guessing
/// gravity from relative stabilization quaternions.
pub(crate) fn camera_gravity_cam_frame(
    data: &TelemetryData,
    skip_secs: f64,
) -> Option<Vector3<f64>> {
    let g = gravity_vector(data, skip_secs)?;
    Vector3::new(g[1], -g[0], -g[2]).try_normalize(1e-6)
}

/// Rotate per-camera gravity vectors into rig space (`g_rig = R_rig2cam[i]^T * g_cam[i]`),
/// verify cross-camera consistency (`angle <= 10°`), and decompose into Reco's
/// [`Framing`](reco_core::calibration::Framing) `(tilt, roll)` angles matching
/// `R_world2rig = Rx(+tilt) * Rz(+roll) * Ry(-yaw)`.
pub(crate) fn rig_framing_from_gravity(
    r_rig2cam: &[Matrix3<f64>],
    g_cams: &[Option<Vector3<f64>>],
) -> Option<(f64, f64)> {
    let mut g_rigs: Vec<Vector3<f64>> = Vec::with_capacity(r_rig2cam.len());
    for (r, g_opt) in r_rig2cam.iter().zip(g_cams) {
        if let Some(g_cam) = g_opt
            && let Some(unit_cam) = g_cam.try_normalize(1e-6)
        {
            g_rigs.push(r.transpose() * unit_cam);
        }
    }
    if g_rigs.is_empty() {
        return None;
    }
    if g_rigs.len() >= 2 {
        for i in 0..g_rigs.len() {
            for j in (i + 1)..g_rigs.len() {
                let angle_deg = g_rigs[i]
                    .dot(&g_rigs[j])
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                if !angle_deg.is_finite() || angle_deg > MAX_GRAVITY_DISAGREEMENT_DEG {
                    log::warn!(
                        "IMU rig gravity rejected: camera {i} vs {j} disagree by {angle_deg:.2} deg (gate {MAX_GRAVITY_DISAGREEMENT_DEG:.1} deg)"
                    );
                    return None;
                }
            }
        }
    }
    let sum = g_rigs.iter().fold(Vector3::zeros(), |acc, v| acc + v);
    let g_rig = sum.try_normalize(1e-6)?;
    let tilt = (-g_rig.z).atan2(-g_rig.y);
    let roll = g_rig.x.clamp(-1.0, 1.0).asin();
    (tilt.is_finite() && roll.is_finite()).then_some((tilt, roll))
}

/// Remove DC, linear, and quadratic trend via exact orthogonal polynomials on `[0..n)`
/// (zero window trimming, zero boundary artifacts), then normalize to zero mean / unit variance.
fn detrend_and_normalize(signal: &[f64]) -> Vec<f64> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }
    let nf = n as f64;
    let raw_rms = (signal.iter().map(|&x| x * x).sum::<f64>() / nf).sqrt();

    // Orthogonal polynomial basis on symmetric centered index `u = i - (n - 1) / 2`:
    //   p0 = 1,  p1 = u,  p2 = u^2 - mean(u^2)
    // Symmetry guarantees <p0, p1> = <p0, p2> = <p1, p2> = 0 identically.
    let mid = 0.5 * (n - 1) as f64;
    let mut sum_y = 0.0_f64;
    let mut sum_u2 = 0.0_f64;
    let mut sum_uy = 0.0_f64;
    for (i, &y) in signal.iter().enumerate() {
        let u = i as f64 - mid;
        sum_y += y;
        sum_u2 += u * u;
        sum_uy += u * y;
    }
    let c0 = sum_y / nf;
    let c1 = if sum_u2 > 0.0 { sum_uy / sum_u2 } else { 0.0 };
    let mean_u2 = sum_u2 / nf;

    let mut sum_p2_sq = 0.0_f64;
    let mut sum_p2_y = 0.0_f64;
    for (i, &y) in signal.iter().enumerate() {
        let u = i as f64 - mid;
        let p2 = u * u - mean_u2;
        sum_p2_sq += p2 * p2;
        sum_p2_y += p2 * y;
    }
    let c2 = if sum_p2_sq > 0.0 {
        sum_p2_y / sum_p2_sq
    } else {
        0.0
    };

    let detrended: Vec<f64> = signal
        .iter()
        .enumerate()
        .map(|(i, &y)| {
            let u = i as f64 - mid;
            let p2 = u * u - mean_u2;
            y - c0 - c1 * u - c2 * p2
        })
        .collect();

    let mean = detrended.iter().sum::<f64>() / nf;
    let var = detrended.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / nf;
    let std = var.sqrt();
    if !std.is_finite() || std <= 1e-12 * raw_rms.max(1.0) {
        return Vec::new();
    }
    detrended.iter().map(|&x| (x - mean) / std).collect()
}

fn resample_signal(signal: &[(f64, f64)], t_start: f64, rate: f64, n: usize) -> Vec<f64> {
    let mut result = Vec::with_capacity(n);
    let mut src_idx = 0;
    for i in 0..n {
        let t = t_start + i as f64 / rate;
        while src_idx + 1 < signal.len() && signal[src_idx + 1].0 < t {
            src_idx += 1;
        }
        if src_idx + 1 >= signal.len() {
            result.push(signal.last().map_or(0.0, |s| s.1));
            continue;
        }
        let (t0, v0) = signal[src_idx];
        let (t1, v1) = signal[src_idx + 1];
        let dt = t1 - t0;
        if dt > 0.0 {
            result.push(v0 + ((t - t0) / dt) * (v1 - v0));
        } else {
            result.push(v0);
        }
    }
    result
}

/// Errors from telemetry extraction.
#[cfg(feature = "io")]
#[derive(Debug, thiserror::Error)]
pub(crate) enum TelemetryError {
    /// Failed to open or read the video file.
    #[error("I/O error: {0}")]
    Io(String),

    /// Failed to parse telemetry from the video file.
    #[error("telemetry parse error: {0}")]
    Parse(String),

    /// Operation was cancelled via the interrupted flag.
    #[error("telemetry extraction cancelled")]
    Cancelled,
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::projection::RigCamera;

    fn make_telemetry_data(gyro: Vec<ImuSample>, accel: Vec<ImuSample>) -> TelemetryData {
        TelemetryData {
            has_native_gyro: !gyro.is_empty(),
            gyro,
            accel,
            #[cfg(feature = "io")]
            truncated_by_cap: false,
            #[cfg(feature = "io")]
            parsed_samples: 0,
            #[cfg(feature = "io")]
            parsed_duration_secs: 0.0,
            #[cfg(feature = "io")]
            has_quaternion: false,
        }
    }

    fn make_gyro_data(samples: Vec<ImuSample>) -> TelemetryData {
        make_telemetry_data(samples, vec![])
    }

    #[test]
    fn estimate_sync_offset_recovers_known_shift() {
        let rate = 200.0;
        let n = 2000;
        let true_offset = 0.75; // right camera started 0.75s later than left
        let pulse = |t: f64| -> f64 {
            let a = (-(t - 3.0).powi(2) / (2.0 * 0.15_f64.powi(2))).exp();
            let b = 0.7 * (-(t - 6.2).powi(2) / (2.0 * 0.2_f64.powi(2))).exp();
            a + b
        };
        let left = make_gyro_data(
            (0..n)
                .map(|i| {
                    let t = i as f64 / rate;
                    ImuSample {
                        t,
                        x: pulse(t),
                        y: 0.0,
                        z: 0.0,
                    }
                })
                .collect(),
        );
        let right = make_gyro_data(
            (0..n)
                .map(|i| {
                    let t = i as f64 / rate;
                    ImuSample {
                        t,
                        x: pulse(t + true_offset),
                        y: 0.0,
                        z: 0.0,
                    }
                })
                .collect(),
        );
        let est = estimate_sync_offset(&left, &right).expect("should recover gyro shift");
        assert!(
            (est - true_offset).abs() < 0.02,
            "expected {true_offset:.3}s, got {est:.3}s"
        );
    }

    #[test]
    fn rig_framing_from_gravity_inverts_world_to_rig_exactly() {
        let true_tilt = 15.0_f64.to_radians();
        let true_roll = -4.2_f64.to_radians();
        let r_w2r = nalgebra::Rotation3::from_axis_angle(&Vector3::x_axis(), true_tilt)
            * nalgebra::Rotation3::from_axis_angle(&Vector3::z_axis(), true_roll);
        let g_rig = r_w2r * Vector3::new(0.0, -1.0, 0.0);
        let sep = 70.0_f64.to_radians();
        let r0 = RigCamera {
            rotation: RigCamera::rodrigues_from_angles(0.0, -0.5 * sep, 0.05),
            ..RigCamera::default()
        }
        .r_rig_to_cam();
        let r1 = RigCamera {
            rotation: RigCamera::rodrigues_from_angles(0.03, 0.5 * sep, -0.04),
            ..RigCamera::default()
        }
        .r_rig_to_cam();
        let g0_cam = r0 * g_rig;
        let g1_cam = r1 * g_rig;
        let (tilt, roll) =
            rig_framing_from_gravity(&[r0, r1], &[Some(g0_cam), Some(g1_cam)]).unwrap();
        assert!((tilt - true_tilt).abs() < 1e-9);
        assert!((roll - true_roll).abs() < 1e-9);
    }

    #[test]
    fn rig_framing_accepts_gopro10_mems_tolerance_and_rejects_misaligned_imu() {
        // Real GoPro HERO10 calibrated rig rotations + accel gravity vectors (~4.2° stereo MEMS tolerance).
        let r0 = RigCamera {
            rotation: [0.0, -0.784_390_263_543_710_1, 0.0],
            ..RigCamera::default()
        }
        .r_rig_to_cam();
        let r1 = RigCamera {
            rotation: [
                -0.000_757_698_171_056_851_9,
                0.784_925_137_565_333,
                0.072_818_794_128_320_11,
            ],
            ..RigCamera::default()
        }
        .r_rig_to_cam();
        let g0 = Vector3::new(0.299_465_5, -0.932_852_4, -0.200_266_9);
        let g1 = Vector3::new(-0.192_094_6, -0.943_838_4, -0.268_828_6);
        let (tilt, roll) = rig_framing_from_gravity(&[r0, r1], &[Some(g0), Some(g1)])
            .expect("real GoPro 10 accel should pass 10 deg gate");
        assert!(
            (tilt.to_degrees() - 20.6).abs() < 0.5,
            "tilt={:.2}",
            tilt.to_degrees()
        );
        assert!(
            (roll.to_degrees() - 1.9).abs() < 0.5,
            "roll={:.2}",
            roll.to_degrees()
        );

        // Cross-camera disagreement > 10° (e.g. wrong axis / inverted camera) must be rejected.
        let r_id = Matrix3::identity();
        let g_level = Vector3::new(0.0, -1.0, 0.0);
        let a = 15.0_f64.to_radians();
        let g_tilted = Vector3::new(a.sin(), -a.cos(), 0.0);
        assert!(
            rig_framing_from_gravity(&[r_id, r_id], &[Some(g_level), Some(g_tilted)]).is_none()
        );
    }

    #[test]
    fn camera_gravity_cam_frame_maps_accel_and_returns_none_without_accel() {
        let with_accel = make_telemetry_data(
            vec![],
            vec![
                ImuSample {
                    t: 0.0,
                    x: 9.81,
                    y: 0.0,
                    z: 0.0,
                };
                50
            ],
        );
        let g = camera_gravity_cam_frame(&with_accel, 0.0).unwrap();
        assert!((g - Vector3::new(0.0, -1.0, 0.0)).norm() < 1e-6);

        let no_accel = make_telemetry_data(vec![], vec![]);
        assert!(camera_gravity_cam_frame(&no_accel, 0.0).is_none());
    }

    #[test]
    fn periodic_gyro_traces_are_rejected_as_ambiguous() {
        let rate = 200.0;
        let n = 3000; // 15s at 200 Hz
        for (period_secs, true_shift) in [(0.5, 0.25), (1.0, 0.35), (2.0, 0.75)] {
            let omega = std::f64::consts::TAU / period_secs;
            let wave =
                |t: f64| -> f64 { 1.2 + 0.8 * (omega * t).sin() + 0.3 * (2.0 * omega * t).cos() };
            let left = make_gyro_data(
                (0..n)
                    .map(|i| {
                        let t = i as f64 / rate;
                        ImuSample {
                            t,
                            x: wave(t),
                            y: 0.0,
                            z: 0.0,
                        }
                    })
                    .collect(),
            );
            let right = make_gyro_data(
                (0..n)
                    .map(|i| {
                        let t = i as f64 / rate;
                        ImuSample {
                            t,
                            x: wave(t + true_shift),
                            y: 0.0,
                            z: 0.0,
                        }
                    })
                    .collect(),
            );
            assert!(
                estimate_sync_offset(&left, &right).is_none(),
                "periodic gyro trace (T={period_secs}s) must be rejected, not yield false offset"
            );
        }
    }

    #[cfg(feature = "io")]
    #[test]
    fn accelerometer_only_telemetry_extracts_gravity_without_gyro() {
        use std::collections::BTreeMap;
        use telemetry_parser::tags_impl::{
            GroupId, TagDescription, TagId, TagValue, TimeVector3, ValueType, Vector3 as TpVec3,
        };
        use telemetry_parser::util::SampleInfo;

        let make_tag = |id: TagId, name: &str, value: TagValue| TagDescription {
            group: GroupId::Accelerometer,
            id,
            native_id: None,
            description: name.to_string(),
            value,
        };

        // Case 1: Untimed i16 accelerometer samples in `g` units without any Gyroscope group.
        let mut accel_map = BTreeMap::new();
        accel_map.insert(
            TagId::Scale,
            make_tag(
                TagId::Scale,
                "Scale",
                TagValue::f64(ValueType::new_parsed(|_| String::new(), 1000.0, Vec::new())),
            ),
        );
        accel_map.insert(
            TagId::Unit,
            make_tag(
                TagId::Unit,
                "Unit",
                TagValue::String(ValueType::new_parsed(
                    |_| String::new(),
                    "g".to_string(),
                    Vec::new(),
                )),
            ),
        );
        accel_map.insert(
            TagId::Orientation,
            make_tag(
                TagId::Orientation,
                "Orientation",
                TagValue::String(ValueType::new_parsed(
                    |_| String::new(),
                    "XYZ".to_string(),
                    Vec::new(),
                )),
            ),
        );
        // Gravity along +X in telemetry_parser normalized frame -> (0, -1, 0) in Reco cam frame.
        let raw_i16 = vec![
            TpVec3 {
                x: 1000_i16,
                y: 0,
                z: 0
            };
            100
        ];
        accel_map.insert(
            TagId::Data,
            make_tag(
                TagId::Data,
                "Data",
                TagValue::Vec_Vector3_i16(ValueType::new_parsed(
                    |_| String::new(),
                    raw_i16,
                    Vec::new(),
                )),
            ),
        );
        let mut grouped = BTreeMap::new();
        grouped.insert(GroupId::Accelerometer, accel_map);
        let samples = vec![SampleInfo {
            sample_index: 0,
            timestamp_ms: 0.0,
            duration_ms: 1000.0,
            tag_map: Some(grouped),
            track_index: 0,
            video_rotation: None,
        }];
        let extracted = extract_accel_from_samples(&samples, false, |io| io);
        assert_eq!(extracted.len(), 100);
        let data = make_telemetry_data(vec![], extracted);
        let g = camera_gravity_cam_frame(&data, 0.2)
            .expect("accel-only telemetry must yield camera gravity vector");
        assert!(
            (g - Vector3::new(0.0, -1.0, 0.0)).norm() < 1e-6,
            "unexpected gravity vector: {g:?}"
        );

        // Case 2: Timestamped Vec_TimeVector3_f64 accelerometer-only track.
        let mut timed_map = BTreeMap::new();
        let timed_vec: Vec<TimeVector3<f64>> = (0..60)
            .map(|i| TimeVector3 {
                t: 10.0 + i as f64 * 0.02,
                x: 9.81,
                y: 0.0,
                z: 0.0,
            })
            .collect();
        timed_map.insert(
            TagId::Data,
            make_tag(
                TagId::Data,
                "Data",
                TagValue::Vec_TimeVector3_f64(ValueType::new_parsed(
                    |_| String::new(),
                    timed_vec,
                    Vec::new(),
                )),
            ),
        );
        let mut grouped2 = BTreeMap::new();
        grouped2.insert(GroupId::Accelerometer, timed_map);
        let samples2 = vec![SampleInfo {
            sample_index: 0,
            timestamp_ms: 0.0,
            duration_ms: 1200.0,
            tag_map: Some(grouped2),
            track_index: 0,
            video_rotation: None,
        }];
        let extracted2 = extract_accel_from_samples(&samples2, false, |io| io);
        assert_eq!(extracted2.len(), 60);
        assert!((extracted2[0].t - 0.0).abs() < 1e-9);
        assert!((extracted2[59].t - 1.18).abs() < 1e-6);
    }

    #[test]
    fn trended_and_flat_gyro_surfaces_are_rejected_while_detrended_bumps_recover() {
        let rate = 200.0;
        let n = 6000; // 30s at 200 Hz

        // 1. Trend + weak 1 Hz sinusoid: mag(t) = 0.005 + 0.001*t + 0.0005*sin(2*pi*t)
        //    Both identical (0.0s) and shifted (0.2s) must be rejected as ambiguous.
        let trend_sine = |t: f64| 0.005 + 0.001 * t + 0.0005 * (std::f64::consts::TAU * t).sin();
        for shift in [0.0, 0.2] {
            let left = make_gyro_data(
                (0..n)
                    .map(|i| {
                        let t = i as f64 / rate;
                        ImuSample {
                            t,
                            x: trend_sine(t),
                            y: 0.0,
                            z: 0.0,
                        }
                    })
                    .collect(),
            );
            let right = make_gyro_data(
                (0..n)
                    .map(|i| {
                        let t = i as f64 / rate;
                        ImuSample {
                            t,
                            x: trend_sine(t + shift),
                            y: 0.0,
                            z: 0.0,
                        }
                    })
                    .collect(),
            );
            assert!(
                estimate_sync_offset(&left, &right).is_none(),
                "trended sinusoidal gyro trace (shift={shift}s) must be rejected, not yield false offset"
            );
        }

        // 2. Pure linear ramp and slow quadratic drift (no localized motion) must be rejected.
        for drift in [
            (|t: f64| 0.005 + 0.001 * t) as fn(f64) -> f64,
            (|t: f64| 0.005 + 0.0001 * t * t) as fn(f64) -> f64,
        ] {
            let trace = make_gyro_data(
                (0..n)
                    .map(|i| {
                        let t = i as f64 / rate;
                        ImuSample {
                            t,
                            x: drift(t),
                            y: 0.0,
                            z: 0.0,
                        }
                    })
                    .collect(),
            );
            assert!(estimate_sync_offset(&trace, &trace).is_none());
        }

        // 3. Linear ramp + genuine non-periodic motion bumps shifted by 0.2s must still
        //    recover the exact sub-sample offset cleanly.
        let true_shift = 0.2;
        let bumped = |t: f64| {
            0.005
                + 0.001 * t
                + 0.8 * (-(t - 5.0).powi(2) / (2.0 * 0.12_f64.powi(2))).exp()
                + 0.6 * (-(t - 13.7).powi(2) / (2.0 * 0.18_f64.powi(2))).exp()
                + 0.5 * (-(t - 21.4).powi(2) / (2.0 * 0.10_f64.powi(2))).exp()
        };
        let left = make_gyro_data(
            (0..n)
                .map(|i| {
                    let t = i as f64 / rate;
                    ImuSample {
                        t,
                        x: bumped(t),
                        y: 0.0,
                        z: 0.0,
                    }
                })
                .collect(),
        );
        let right = make_gyro_data(
            (0..n)
                .map(|i| {
                    let t = i as f64 / rate;
                    ImuSample {
                        t,
                        x: bumped(t + true_shift),
                        y: 0.0,
                        z: 0.0,
                    }
                })
                .collect(),
        );
        let est = estimate_sync_offset(&left, &right)
            .expect("trended trace with real non-periodic bumps must recover offset");
        assert!(
            (est - true_shift).abs() < 0.01,
            "expected {true_shift:.3}s, got {est:.3}s"
        );
    }

    #[cfg(feature = "io")]
    #[test]
    fn buffered_telemetry_extraction_coalesces_reads_and_respects_cancellation() {
        use std::io::{Cursor, Read, Seek, SeekFrom};
        use std::sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering as AtomicOrdering},
        };

        struct CountingReader {
            inner: Cursor<Vec<u8>>,
            read_calls: Arc<AtomicUsize>,
            buf_lens: Arc<Mutex<Vec<usize>>>,
        }

        impl Read for CountingReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.read_calls.fetch_add(1, AtomicOrdering::Relaxed);
                self.buf_lens.lock().unwrap().push(buf.len());
                self.inner.read(buf)
            }
        }

        impl Seek for CountingReader {
            fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
                self.inner.seek(pos)
            }
        }

        // Build a ~160 KiB Gyroflow GCSV log (~4,000 rows) so unbuffered csv::Reader
        // (8 KiB chunks) issues ~20+ read() calls while the 256 KiB BufReader coalesces
        // the parse pass into a single underlying fill.
        let mut gcsv = String::from(
            "GYROFLOW IMU LOG\n\
             version,1.3\n\
             id,test_cam\n\
             vendor,gcsv\n\
             tscale,0.005\n\
             gscale,1.0\n\
             ascale,1.0\n\
             orientation,XYZ\n\
             t,gx,gy,gz,ax,ay,az\n",
        );
        let row_count = 4000usize;
        for i in 0..row_count {
            gcsv.push_str(&format!("{i},0.10,-0.20,0.30,1.000,0.000,0.000\n"));
        }
        let bytes = gcsv.into_bytes();
        assert!(
            bytes.len() > 100 * 1024 && bytes.len() < TELEMETRY_READ_BUFFER_BYTES,
            "fixture should sit between 100 KiB and 256 KiB, got {} bytes",
            bytes.len()
        );
        let virtual_path = Path::new("synthetic_telemetry.gcsv");

        // Unbuffered baseline through telemetry_parser directly.
        let unbuf_reads = Arc::new(AtomicUsize::new(0));
        let unbuf_lens = Arc::new(Mutex::new(Vec::new()));
        let mut unbuf_reader = CountingReader {
            inner: Cursor::new(bytes.clone()),
            read_calls: Arc::clone(&unbuf_reads),
            buf_lens: Arc::clone(&unbuf_lens),
        };
        let baseline_input = telemetry_parser::Input::from_stream_with_options(
            &mut unbuf_reader,
            bytes.len(),
            virtual_path,
            |_| {},
            Arc::new(AtomicBool::new(false)),
            telemetry_parser::InputOptions::default(),
        )
        .expect("baseline unbuffered gcsv parse");
        let baseline = extract_from_input(&baseline_input);
        let baseline_read_count = unbuf_reads.load(AtomicOrdering::Relaxed);
        assert!(
            baseline_read_count >= 12,
            "expected unbuffered parse to issue many small reads, got {baseline_read_count}"
        );

        // Buffered extraction via extract_from_reader.
        let buf_reads = Arc::new(AtomicUsize::new(0));
        let buf_lens = Arc::new(Mutex::new(Vec::new()));
        let buf_reader = CountingReader {
            inner: Cursor::new(bytes.clone()),
            read_calls: Arc::clone(&buf_reads),
            buf_lens: Arc::clone(&buf_lens),
        };
        let interrupted = AtomicBool::new(false);
        let buffered = extract_from_reader(
            buf_reader,
            bytes.len(),
            virtual_path,
            1.0,
            &interrupted,
            &mut |_| {},
        )
        .expect("buffered gcsv parse");
        let buffered_read_count = buf_reads.load(AtomicOrdering::Relaxed);
        assert!(
            buffered_read_count * 3 <= baseline_read_count,
            "256 KiB BufReader should drastically reduce read calls (buffered={buffered_read_count}, unbuffered={baseline_read_count})"
        );
        assert!(
            buf_lens
                .lock()
                .unwrap()
                .contains(&TELEMETRY_READ_BUFFER_BYTES),
            "expected BufReader to issue {TELEMETRY_READ_BUFFER_BYTES}-byte reads, got {:?}",
            buf_lens.lock().unwrap()
        );
        assert!(buffered.has_native_gyro);
        assert_eq!(buffered.gyro.len(), baseline.gyro.len());
        assert_eq!(buffered.accel.len(), baseline.accel.len());
        assert_eq!(buffered.gyro.len(), row_count);
        let g = camera_gravity_cam_frame(&buffered, 0.0)
            .expect("buffered accel track must preserve gravity vector");
        assert!(
            (g - Vector3::new(0.0, -1.0, 0.0)).norm() < 1e-6,
            "unexpected gravity vector: {g:?}"
        );

        // Disk extract() smoke test + cancellation check (RAII temp dir cleanup).
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TempDirGuard(
            std::env::temp_dir().join(format!("reco-telem-buf-{}", std::process::id())),
        );
        let _ = std::fs::remove_dir_all(&dir.0);
        std::fs::create_dir_all(&dir.0).unwrap();
        let disk_path = dir.0.join("clip.gcsv");
        std::fs::write(&disk_path, &bytes).unwrap();
        let from_disk = extract(&disk_path, 1.0, &AtomicBool::new(false), &mut |_| {})
            .expect("disk buffered telemetry extract");
        assert_eq!(from_disk.gyro.len(), row_count);
        assert_eq!(from_disk.accel.len(), row_count);

        let cancelled = extract(&disk_path, 1.0, &AtomicBool::new(true), &mut |_| {});
        assert!(
            matches!(cancelled, Err(TelemetryError::Cancelled)),
            "expected Cancelled, got {cancelled:?}"
        );
    }

    #[cfg(feature = "io")]
    #[test]
    fn seek_aware_reader_avoids_read_amplification_on_strided_seeks_and_coalesces_sequential() {
        use std::io::{Cursor, Read, Seek, SeekFrom};
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        struct StatsReader {
            inner: Cursor<Vec<u8>>,
            read_calls: Arc<AtomicUsize>,
            bytes_read: Arc<AtomicUsize>,
            seek_calls: Arc<AtomicUsize>,
        }

        impl Read for StatsReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.read_calls.fetch_add(1, AtomicOrdering::Relaxed);
                let n = self.inner.read(buf)?;
                self.bytes_read.fetch_add(n, AtomicOrdering::Relaxed);
                Ok(n)
            }
        }

        impl Seek for StatsReader {
            fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
                self.seek_calls.fetch_add(1, AtomicOrdering::Relaxed);
                self.inner.seek(pos)
            }
        }

        // 8 MiB synthetic interleaved stream: pattern byte encodes (offset / 1024) mod 251.
        let total_len = 8 * 1024 * 1024;
        let mut data = vec![0u8; total_len];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i / 1024) % 251) as u8;
        }

        let read_calls = Arc::new(AtomicUsize::new(0));
        let bytes_read = Arc::new(AtomicUsize::new(0));
        let seek_calls = Arc::new(AtomicUsize::new(0));
        let mut reader = SeekAwareBufReader::with_capacity(
            TELEMETRY_READ_BUFFER_BYTES,
            StatsReader {
                inner: Cursor::new(data.clone()),
                read_calls: Arc::clone(&read_calls),
                bytes_read: Arc::clone(&bytes_read),
                seek_calls: Arc::clone(&seek_calls),
            },
        );

        // 1. Strided random seeks (e.g., MP4 interleaved metadata samples: 1 KiB every 512 KiB).
        let mut sample = [0u8; 1024];
        for idx in 1..16usize {
            let offset = (idx * 512 * 1024) as u64;
            reader.seek(SeekFrom::Start(offset)).unwrap();
            reader.read_exact(&mut sample).unwrap();
            let expected = ((offset as usize / 1024) % 251) as u8;
            assert!(sample.iter().all(|&b| b == expected));
        }
        assert_eq!(
            bytes_read.load(AtomicOrdering::Relaxed),
            15 * 1024,
            "strided seeks must read exact sample bytes without 256 KiB amplification"
        );

        // 2. Contiguous sequential reads after a jump activate 256 KiB buffering and serve
        //    in-window SeekFrom::Start hits without extra underlying reads or seeks.
        let seq_start = 1024 * 1024u64;
        reader.seek(SeekFrom::Start(seq_start)).unwrap();
        let reads_before = read_calls.load(AtomicOrdering::Relaxed);
        let mut chunk = [0u8; 4096];
        for step in 0..32usize {
            reader.read_exact(&mut chunk).unwrap();
            let expected_start = seq_start as usize + step * 4096;
            assert_eq!(chunk, data[expected_start..expected_start + 4096]);
        }
        let reads_for_seq = read_calls.load(AtomicOrdering::Relaxed) - reads_before;
        assert!(
            reads_for_seq <= 2,
            "32x4 KiB sequential reads should coalesce into at most 2 underlying reads (1 direct + 1 fill), got {reads_for_seq}"
        );

        // Seek back inside the cached window: must incur zero underlying reads or seeks.
        let reads_before_hit = read_calls.load(AtomicOrdering::Relaxed);
        let seeks_before_hit = seek_calls.load(AtomicOrdering::Relaxed);
        reader.seek(SeekFrom::Start(seq_start + 8192)).unwrap();
        reader.read_exact(&mut chunk).unwrap();
        assert_eq!(
            chunk,
            data[seq_start as usize + 8192..seq_start as usize + 8192 + 4096]
        );
        assert_eq!(read_calls.load(AtomicOrdering::Relaxed), reads_before_hit);
        assert_eq!(seek_calls.load(AtomicOrdering::Relaxed), seeks_before_hit);
    }
}
