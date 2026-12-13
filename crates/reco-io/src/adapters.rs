//! Trait adapters: wrap backend-specific types into `reco_core` traits.

#[cfg(feature = "ffmpeg")]
use crate::ffmpeg;
#[cfg(feature = "ffmpeg")]
use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};

// -- FFmpeg File Source inspection --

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
#[cfg(feature = "ffmpeg")]
pub fn inspect_recordings(inputs: &[crate::FileInput]) -> Vec<RecordingInspection> {
    probe_recordings(inputs).reports
}

/// Metadata collected across all segments of each camera input in a single pass.
#[cfg(feature = "ffmpeg")]
pub(crate) struct ProbedRecordings {
    /// Per-camera estimated segment frame counts (`None` if any segment count is unknown).
    pub counts: Vec<Option<Vec<u64>>>,
    /// Per-camera exact per-segment index frame counts (`None` for non-indexed segments).
    pub exact_counts: Vec<Vec<Option<u64>>>,
    /// Per-camera reconciled chain colour (`full_range`, `ColorMetadata`) or first chain error.
    pub chain_colors: Vec<Result<(bool, ffmpeg::ColorMetadata), (std::path::PathBuf, String)>>,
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
    let mut chain_colors = Vec::with_capacity(inputs.len());
    let counts = inputs
        .iter()
        .enumerate()
        .map(|(camera, input)| {
            let mut issues = RecordingInspection::default();
            let mut baseline = None;
            let mut cam_exact = Vec::with_capacity(input.len());
            let mut cam_color: Option<Result<(bool, ffmpeg::ColorMetadata), (std::path::PathBuf, String)>> = None;
            let first_path = input.first();
            let counts = input
                .segments()
                .iter()
                .enumerate()
                .map(|(index, path)| {
                    let metadata = if index == 0
                        && let Some(Some(preprobed)) = first_segments.get(camera)
                    {
                        Ok(*preprobed)
                    } else {
                        ffmpeg::decoder::probe_recording(path)
                    };
                    match metadata {
                        Ok(metadata) => {
                            if index == 0 {
                                issues.first_size = Some(metadata.size);
                                issues.first_rate = metadata.rate.map(|r| (r.0, r.1));
                                cam_color = Some(Ok((metadata.full_range, metadata.color)));
                            } else if let Some(Ok((ref full_range, ref mut color))) = cam_color {
                                if metadata.full_range != *full_range {
                                    cam_color = Some(Err((
                                        path.clone(),
                                        format!(
                                            "chained segment {}: format conversion: segment color ranges differ ({} and {})",
                                            path.display(),
                                            first_path.display(),
                                            path.display()
                                        ),
                                    )));
                                } else {
                                    match color.matches_description(metadata.color) {
                                        Ok(true) => *color = color.or(metadata.color),
                                        Ok(false) => {
                                            cam_color = Some(Err((
                                                path.clone(),
                                                format!(
                                                    "chained segment {}: format conversion: segment color metadata differ ({}: {color}; {}: {})",
                                                    path.display(),
                                                    first_path.display(),
                                                    path.display(),
                                                    metadata.color
                                                ),
                                            )));
                                        }
                                        Err(reason) => {
                                            cam_color = Some(Err((
                                                path.clone(),
                                                format!(
                                                    "chained segment {}: format conversion: {reason}",
                                                    path.display()
                                                ),
                                            )));
                                        }
                                    }
                                }
                            }
                            let settings = (metadata.size, metadata.rate, metadata.rotation);
                            let first = *baseline.get_or_insert(settings);
                            issues.different.push(first != settings);
                            let mut warning = String::new();
                            if first != settings {
                                let mut diffs = Vec::new();
                                if first.0 != settings.0 {
                                    diffs.push(format!(
                                        "resolution {} × {} (expected {} × {})",
                                        settings.0.0, settings.0.1, first.0.0, first.0.1
                                    ));
                                }
                                if first.1 != settings.1 {
                                    diffs.push(format!(
                                        "frame rate {} (expected {})",
                                        recording_rate(settings.1),
                                        recording_rate(first.1)
                                    ));
                                }
                                if first.2 != settings.2 {
                                    diffs.push(format!(
                                        "rotation {}° (expected {}°)",
                                        settings.2, first.2
                                    ));
                                }
                                warning = format!(
                                    "{}: {}.",
                                    path.file_name()
                                        .unwrap_or(path.as_os_str())
                                        .to_string_lossy(),
                                    diffs.join("; ")
                                );
                                issues.warnings.push(warning.clone());
                            }
                            issues.recording_warnings.push(warning);
                            cam_exact.push(metadata.exact_frames);
                            metadata.frames
                        }
                        Err(error) => {
                            if cam_color.as_ref().is_none_or(Result::is_ok) {
                                cam_color = Some(Err((
                                    path.clone(),
                                    format!("chained segment {}: {error}", path.display()),
                                )));
                            }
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
                .collect::<Vec<_>>()
                .into_iter()
                .collect();
            exact_counts.push(cam_exact);
            chain_colors.push(
                cam_color.unwrap_or_else(|| Ok((false, ffmpeg::ColorMetadata::default()))),
            );
            warnings.push(issues);
            cameras.push(baseline);
            counts
        })
        .collect();

    if let Some(Some(first)) = cameras.first() {
        for (index, settings) in cameras.iter().enumerate().skip(1) {
            if let Some(settings) = settings {
                let mut diffs = Vec::new();
                if first.0 != settings.0 {
                    diffs.push(format!(
                        "Camera resolutions differ: {} × {} and {} × {}. Per-camera dimensions are supported; each camera needs its matching lens setup.",
                        first.0.0, first.0.1, settings.0.0, settings.0.1
                    ));
                }
                if let (Some(left), Some(right)) = (first.1, settings.1)
                    && left != right
                {
                    diffs.push(format!(
                        "Camera frame rates differ: {:.3} and {:.3} fps. Reco pairs frames without resampling. Different rates can drift; use the same frame rate.",
                        left.0 as f64 / left.1 as f64,
                        right.0 as f64 / right.1 as f64
                    ));
                }
                if !diffs.is_empty() {
                    warnings[index].different.fill(true);
                    for warning in &mut warnings[index].recording_warnings {
                        if !warning.is_empty() {
                            warning.push_str("\n\n");
                        }
                        warning.push_str(&diffs.join("\n\n"));
                    }
                }
                warnings[0].warnings.extend(diffs.clone());
                warnings[index].warnings.extend(diffs);
            }
        }
    }
    ProbedRecordings {
        counts,
        exact_counts,
        chain_colors,
        reports: warnings,
    }
}

#[cfg(feature = "ffmpeg")]
fn recording_rate(rate: Option<ffmpeg_next::Rational>) -> String {
    rate.map_or_else(
        || "unknown".into(),
        |r| format!("{:.3} fps", f64::from(r.0) / f64::from(r.1)),
    )
}

// -- FFmpeg File Encoder --

/// File encoder backed by FFmpeg implementing [`OutputSink`].
#[cfg(feature = "ffmpeg")]
pub struct FfmpegFileEncoder {
    inner: ffmpeg::encoder::VideoEncoder,
}

#[cfg(feature = "ffmpeg")]
impl FfmpegFileEncoder {
    /// Encode limited-range rendered frames using the configured colour matrix.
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
        Self::with_live_audio(
            path,
            width,
            height,
            fps,
            config,
            None,
            reco_core::render::color::YuvColor::delivery(matrix),
        )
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
        let inner = ffmpeg::encoder::VideoEncoder::new_rendered(
            path,
            width,
            height,
            ffmpeg_next::Rational(fps.0, fps.1),
            config,
            audio,
            output_color,
        )
        .map_err(|e| match e {
            ffmpeg::encoder::EncodeError::Cancelled => SinkError::Cancelled,
            _ => SinkError::Init {
                reason: e.to_string(),
            },
        })?;
        Ok(Self { inner })
    }

    /// Active encoder name (e.g. "libx264", "h264_nvenc").
    pub fn encoder_name(&self) -> &str {
        self.inner.encoder_name()
    }

    /// Configured `(width, height)` frame dimensions in pixels.
    pub fn dimensions(&self) -> (u32, u32) {
        self.inner.dimensions()
    }

    /// Observe optional streaming while owned by a session worker or after finalization.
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
        let res = match frame.format {
            PixelFormat::Nv12 => self.inner.write_nv12_frame(frame.data, frame.pts_us),
            PixelFormat::Rgba8 => self.inner.write_frame(frame.data, frame.pts_us),
            PixelFormat::P010 => self.inner.write_p010_frame(frame.data, frame.pts_us),
        };
        res.map_err(|e| match e {
            ffmpeg::encoder::EncodeError::Cancelled => SinkError::Cancelled,
            _ => SinkError::Consume {
                frame_index: None,
                reason: e.to_string(),
            },
        })
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        self.inner.finish().map_err(|e| match e {
            ffmpeg::encoder::EncodeError::Cancelled => SinkError::Cancelled,
            _ => SinkError::Finish {
                reason: e.to_string(),
            },
        })
    }
}
