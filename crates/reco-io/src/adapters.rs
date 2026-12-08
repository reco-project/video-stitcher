//! Trait adapters: wrap backend-specific types into `reco_core` traits.
//!
//! These are thin wrappers that bridge the gap between backend APIs
//! (FFmpeg, GStreamer) and the `FrameSource`/`Encoder` traits defined
//! in `reco-core`. Backend code stays clean and trait-free; all trait
//! plumbing lives here.

#[cfg(feature = "ffmpeg")]
use crate::ffmpeg;
#[cfg(feature = "ffmpeg")]
use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};

// -- FFmpeg File Source --

/// Settings differences for one camera, relative to its first recording.
#[cfg(feature = "ffmpeg")]
#[derive(Default)]
pub struct RecordingInspection {
    /// Encoded dimensions of the first recording, if probing succeeded.
    pub first_size: Option<(u32, u32)>,
    /// Frame rate of the first recording as a numerator and denominator.
    pub first_rate: Option<(i32, i32)>,
    /// Human-readable inspection warnings, including cross-camera differences.
    pub warnings: Vec<String>,
    /// Diagnostic text for each recording, in input order. Empty entries have no reported issue.
    pub recording_warnings: Vec<String>,
    /// One flag per recording. Cross-camera differences mark the nonbaseline camera.
    pub different: Vec<bool>,
}

/// Inspect every selected recording independently of decoder initialization.
///
/// Compares encoded dimensions, frame rate and display-matrix rotation within each camera's chain. Rotation differences between cameras are allowed.
/// Different camera dimensions can be supported; differing frame rates are
/// not resampled by the frame-pairing source. No warning certifies lens identity.
#[cfg(feature = "ffmpeg")]
pub fn inspect_recordings(inputs: &[crate::FileInput]) -> Vec<RecordingInspection> {
    probe_recordings(inputs).reports
}

/// Metadata collected across all segments of each camera input.
#[cfg(feature = "ffmpeg")]
pub(crate) struct ProbedRecordings {
    /// Per-camera estimated segment frame counts (None if any segment count is unknown).
    pub counts: Vec<Option<Vec<u64>>>,
    /// Per-camera exact per-segment index frame counts (None for non-indexed segments).
    pub exact_counts: Vec<Vec<Option<u64>>>,
    pub reports: Vec<RecordingInspection>,
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn probe_recordings(inputs: &[crate::FileInput]) -> ProbedRecordings {
    probe_recordings_with_first(inputs, &[])
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn probe_recordings_with_first(
    inputs: &[crate::FileInput],
    first_segments: &[Option<ffmpeg::decoder::RecordingMetadata>],
) -> ProbedRecordings {
    let mut warnings = Vec::new();
    let mut cameras = Vec::new();
    let mut exact_counts = Vec::with_capacity(inputs.len());
    let counts = inputs
        .iter()
        .enumerate()
        .map(|(camera, input)| {
            let mut issues = RecordingInspection::default();
            let mut baseline = None;
            let mut cam_exact = Vec::with_capacity(input.len());
            let counts = input
                .segments()
                .iter()
                .enumerate()
                .map(|(index, path)| {
                    let metadata = if index == 0
                        && let Some(Some(preprobed)) = first_segments.get(camera)
                    {
                        Ok(ffmpeg::decoder::RecordingMetadata {
                            frames: preprobed.frames,
                            exact_frames: preprobed.exact_frames,
                            size: preprobed.size,
                            rate: preprobed.rate,
                            rotation: preprobed.rotation,
                        })
                    } else {
                        ffmpeg::decoder::probe_recording(path)
                    };
                    match metadata {
                        Ok(metadata) => {
                            if index == 0 {
                                issues.first_size = Some(metadata.size);
                                issues.first_rate = metadata.rate.map(|rate| (rate.0, rate.1));
                            }
                            let settings = (metadata.size, metadata.rate, metadata.rotation);
                            let first = *baseline.get_or_insert(settings);
                            issues.different.push(first != settings);
                            let mut warning = String::new();
                            if first != settings {
                                let mut differences = Vec::new();
                                if first.0 != settings.0 {
                                    differences.push(format!(
                                        "resolution {} × {} (expected {} × {})",
                                        settings.0.0, settings.0.1, first.0.0, first.0.1
                                    ));
                                }
                                if first.1 != settings.1 {
                                    differences.push(format!(
                                        "frame rate {} (expected {})",
                                        recording_rate(settings.1),
                                        recording_rate(first.1)
                                    ));
                                }
                                if first.2 != settings.2 {
                                    differences.push(format!(
                                        "rotation {}° (expected {}°)",
                                        settings.2, first.2
                                    ));
                                }
                                warning = format!(
                                    "{}: {}.",
                                    path.file_name()
                                        .unwrap_or(path.as_os_str())
                                        .to_string_lossy(),
                                    differences.join("; ")
                                );
                                issues.warnings.push(warning.clone());
                            }
                            issues.recording_warnings.push(warning);
                            cam_exact.push(metadata.exact_frames);
                            metadata.frames
                        }
                        Err(error) => {
                            issues.different.push(true);
                            let warning = format!(
                                "{}: recording settings could not be checked: {error}",
                                path.display()
                            );
                            issues.warnings.push(warning.clone());
                            issues.recording_warnings.push(warning);
                            cam_exact.push(None);
                            None
                        }
                    }
                })
                // Visit every file even after an unknown count.
                .collect::<Vec<_>>()
                .into_iter()
                .collect();
            exact_counts.push(cam_exact);
            warnings.push(issues);
            cameras.push(baseline);
            counts
        })
        .collect();
    if let Some(Some(first)) = cameras.first() {
        for (index, settings) in cameras.iter().enumerate().skip(1) {
            if let Some(settings) = settings {
                let mut differences = Vec::new();
                if first.0 != settings.0 {
                    differences.push(format!("Camera resolutions differ: {} × {} and {} × {}. Per-camera dimensions are supported; each camera needs its matching lens setup.", first.0.0, first.0.1, settings.0.0, settings.0.1));
                }
                if let (Some(left), Some(right)) = (first.1, settings.1)
                    && left != right
                {
                    differences.push(format!("Camera frame rates differ: {:.3} and {:.3} fps. Reco pairs frames without resampling. Different rates can drift; use the same frame rate.", left.0 as f64 / left.1 as f64, right.0 as f64 / right.1 as f64));
                }
                if !differences.is_empty() {
                    warnings[index].different.fill(true);
                    for warning in &mut warnings[index].recording_warnings {
                        if !warning.is_empty() {
                            warning.push_str("\n\n");
                        }
                        warning.push_str(&differences.join("\n\n"));
                    }
                }
                warnings[0].warnings.extend(differences.clone());
                warnings[index].warnings.extend(differences);
            }
        }
    }
    ProbedRecordings {
        counts,
        exact_counts,
        reports: warnings,
    }
}

#[cfg(feature = "ffmpeg")]
fn recording_rate(rate: Option<ffmpeg_next::Rational>) -> String {
    rate.map_or_else(
        || "unknown".into(),
        |rate| format!("{:.3} fps", f64::from(rate.0) / f64::from(rate.1)),
    )
}

// -- FFmpeg File Encoder --

/// File encoder backed by FFmpeg.
///
/// Thin wrapper around `ffmpeg::encoder::VideoEncoder` that implements
/// the `reco_core::sink::OutputSink` trait.
#[cfg(feature = "ffmpeg")]
pub struct FfmpegFileEncoder {
    inner: ffmpeg::encoder::VideoEncoder,
}

#[cfg(feature = "ffmpeg")]
impl FfmpegFileEncoder {
    /// Encode limited-range rendered frames using the configured colour matrix.
    /// The sink requests NV12 for 8-bit output or P010LE for 10-bit output.
    ///
    /// Raw camera planes belong in [`ffmpeg::encoder::VideoEncoder`] instead.
    pub fn new(
        path: &std::path::Path,
        width: u32,
        height: u32,
        fps: (i32, i32),
        config: &ffmpeg::encoder::EncoderConfig,
    ) -> Result<Self, SinkError> {
        let matrix = config
            .color_metadata
            .matrix()
            .map_err(|reason| SinkError::Init { reason })?;
        let color = reco_core::render::color::YuvColor::delivery(matrix);
        Self::with_live_audio(path, width, height, fps, config, None, color)
    }

    pub(crate) fn with_live_audio(
        path: &std::path::Path,
        width: u32,
        height: u32,
        fps: (i32, i32),
        config: &ffmpeg::encoder::EncoderConfig,
        audio: Option<ffmpeg::live_audio::LiveAudio>,
        output_color: reco_core::render::color::YuvColor,
    ) -> Result<Self, SinkError> {
        let fps_rational = ffmpeg_next::Rational(fps.0, fps.1);
        let inner = ffmpeg::encoder::VideoEncoder::new_rendered(
            path,
            width,
            height,
            fps_rational,
            config,
            audio,
            output_color,
        )
        .map_err(|e| {
            if matches!(e, ffmpeg::encoder::EncodeError::Cancelled) {
                SinkError::Cancelled
            } else {
                SinkError::Init {
                    reason: e.to_string(),
                }
            }
        })?;
        Ok(Self { inner })
    }

    /// The name of the active encoder (e.g. "libx264", "h264_nvenc").
    pub fn encoder_name(&self) -> &str {
        self.inner.encoder_name()
    }

    /// Configured `(width, height)` frame dimensions in pixels.
    pub fn dimensions(&self) -> (u32, u32) {
        self.inner.dimensions()
    }

    /// Observe optional streaming while this sink is owned by a session worker, or after finalization.
    pub fn stream_monitor(&self) -> Option<ffmpeg::encoder::StreamMonitor> {
        self.inner.stream_monitor()
    }
}

#[cfg(feature = "ffmpeg")]
impl OutputSink for FfmpegFileEncoder {
    fn name(&self) -> &str {
        self.inner.encoder_name()
    }

    fn wants(&self) -> SinkInput {
        SinkInput::CpuBytes(self.inner.input_pixel_format())
    }

    fn expected_dims(&self) -> Option<(u32, u32)> {
        Some(self.inner.dimensions())
    }

    fn consume(&mut self, frame: OutputFrame<'_>) -> Result<(), SinkError> {
        let result = match frame.format {
            PixelFormat::Nv12 => self.inner.write_nv12_frame(frame.data, frame.pts_us),
            PixelFormat::Rgba8 => self.inner.write_frame(frame.data, frame.pts_us),
            PixelFormat::P010 => self.inner.write_p010_frame(frame.data, frame.pts_us),
        };
        result.map_err(|e| match e {
            ffmpeg::encoder::EncodeError::Cancelled => SinkError::Cancelled,
            _ => SinkError::Consume {
                frame_index: None,
                reason: e.to_string(),
            },
        })
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        self.inner.finish().map_err(|e| {
            if matches!(e, ffmpeg::encoder::EncodeError::Cancelled) {
                SinkError::Cancelled
            } else {
                SinkError::Finish {
                    reason: e.to_string(),
                }
            }
        })
    }
}
