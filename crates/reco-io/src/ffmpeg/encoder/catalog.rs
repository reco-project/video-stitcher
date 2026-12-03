//! Declarative encoder catalog, platform filtering, and selection validation.
//!
//! Each supported FFmpeg video encoder is described once in [`ALL_ENCODERS`]
//! with its codec, hardware family, CPU/GPU staging path, and quality model.

extern crate ffmpeg_next as ffmpeg;

use ffmpeg::format::Pixel;
use ffmpeg::{codec, encoder};

use super::{EncodeError, EncoderConfig};
use crate::output::{BitDepth, Codec, Quality};

impl Codec {
    pub(super) const fn id(self) -> codec::Id {
        match self {
            Self::H264 => codec::Id::H264,
            Self::HEVC => codec::Id::HEVC,
            Self::AV1 => codec::Id::AV1,
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::HEVC => "HEVC",
            Self::AV1 => "AV1",
        }
    }
}

/// How CPU frames are staged and delivered to an FFmpeg video encoder.
///
/// Replaces the implicit `Pixel::VAAPI` sentinel with an explicit model of the
/// encoder's input format, CPU staging format, and whether explicit VAAPI
/// surface upload is required.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StagingMode {
    /// CPU stages NV12 and hands it directly to the encoder (implicit driver upload).
    Nv12,
    /// CPU stages planar YUV420P for software encoders.
    Yuv420p,
    /// CPU stages P010LE for Main 10 hardware encoders with implicit upload.
    P010,
    /// CPU stages planar YUV420P10LE for libx265.
    Yuv420p10,
    /// CPU stages NV12 or P010LE and uploads it to a VAAPI surface.
    VaapiSurface(BitDepth),
}

impl StagingMode {
    /// Human-readable staging label for generated docs.
    #[cfg(test)]
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Nv12 => "NV12",
            Self::Yuv420p => "YUV420P",
            Self::P010 => "P010LE",
            Self::Yuv420p10 => "YUV420P10LE",
            Self::VaapiSurface(BitDepth::Eight) => "VAAPI (NV12)",
            Self::VaapiSurface(BitDepth::Ten) => "VAAPI (P010)",
        }
    }

    /// Pixel format configured on the FFmpeg `AVCodecContext`.
    pub(super) const fn encoder_pixel_format(self) -> Pixel {
        match self {
            Self::VaapiSurface(_) => Pixel::VAAPI,
            _ => self.staging_pixel_format(),
        }
    }

    /// CPU software pixel format for the reusable staging frame.
    pub(super) const fn staging_pixel_format(self) -> Pixel {
        match self {
            Self::Nv12 | Self::VaapiSurface(BitDepth::Eight) => Pixel::NV12,
            Self::Yuv420p => Pixel::YUV420P,
            Self::P010 | Self::VaapiSurface(BitDepth::Ten) => Pixel::P010LE,
            Self::Yuv420p10 => Pixel::YUV420P10LE,
        }
    }

    /// Whether frames must be transferred via [`super::super::hw_upload::HardwareUpload`].
    pub(super) const fn uses_vaapi_upload(self) -> bool {
        matches!(self, Self::VaapiSurface(_))
    }
}

/// Hardware or software backend family for an FFmpeg encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncoderFamily {
    Nvenc,
    Qsv,
    VideoToolbox,
    Amf,
    Vaapi,
    V4l2M2m,
    MediaCodec,
    MediaFoundation,
    Software,
}

impl EncoderFamily {
    /// Human-readable backend family label for capability reports and docs.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Nvenc => "NVENC",
            Self::Qsv => "QuickSync",
            Self::VideoToolbox => "VideoToolbox",
            Self::Amf => "AMF",
            Self::Vaapi => "VAAPI",
            Self::V4l2M2m => "V4L2 M2M",
            Self::MediaCodec => "MediaCodec",
            Self::MediaFoundation => "MediaFoundation",
            Self::Software => "Software",
        }
    }

    /// Whether this backend uses hardware acceleration.
    pub(crate) const fn is_hardware(self) -> bool {
        !matches!(self, Self::Software)
    }

    /// Infer backend family from a custom user-supplied encoder name suffix.
    pub(super) fn from_suffix(name: &str) -> Option<Self> {
        if name.ends_with("_nvenc") {
            Some(Self::Nvenc)
        } else if name.ends_with("_qsv") {
            Some(Self::Qsv)
        } else if name.ends_with("_videotoolbox") {
            Some(Self::VideoToolbox)
        } else if name.ends_with("_amf") {
            Some(Self::Amf)
        } else if name.ends_with("_vaapi") {
            Some(Self::Vaapi)
        } else if name.ends_with("_v4l2m2m") {
            Some(Self::V4l2M2m)
        } else if name.ends_with("_mediacodec") {
            Some(Self::MediaCodec)
        } else if name.ends_with("_mf") {
            Some(Self::MediaFoundation)
        } else {
            None
        }
    }

    /// Whether automatic encoder selection may consider this backend on the current platform.
    pub(super) fn auto_candidate_allowed(self, name: &str, bit_depth: BitDepth) -> bool {
        let _ = (name, bit_depth);
        match self {
            Self::Nvenc => cfg!(any(target_os = "linux", target_os = "windows")),
            Self::Qsv => {
                #[cfg(not(any(target_os = "linux", target_os = "windows")))]
                {
                    false
                }
                #[cfg(target_os = "linux")]
                {
                    if bit_depth == BitDepth::Eight
                        && let Some(vaapi_name) = vaapi_peer_encoder(name)
                        && encoder::find_by_name(vaapi_name).is_some()
                    {
                        return false;
                    }
                    true
                }
                #[cfg(target_os = "windows")]
                {
                    true
                }
            }
            Self::VideoToolbox => cfg!(target_os = "macos"),
            Self::Amf | Self::MediaFoundation => cfg!(target_os = "windows"),
            Self::Vaapi | Self::V4l2M2m => cfg!(target_os = "linux"),
            Self::MediaCodec => cfg!(target_os = "android"),
            Self::Software => true,
        }
    }

    /// Validate an explicit `config.device` value for this backend family.
    pub(super) fn validate_device(self, name: &str, device: &str) -> Result<(), EncodeError> {
        if device.is_empty() || device.contains('\0') {
            return Err(EncodeError::InvalidConfig(
                "device must be nonempty and contain no NUL bytes".into(),
            ));
        }
        match self {
            Self::Nvenc => {
                if device.parse::<u32>().is_err() {
                    return Err(EncodeError::InvalidConfig(
                        "NVENC device must be a nonnegative GPU index".into(),
                    ));
                }
                Ok(())
            }
            Self::Vaapi => Ok(()),
            _ => Err(EncodeError::InvalidConfig(format!(
                "explicit device selection is not supported for {name}"
            ))),
        }
    }

    /// Whether a custom (non-catalog) encoder with this family suffix supports numeric quality.
    pub(super) const fn supports_numeric_quality_fallback(self) -> bool {
        matches!(
            self,
            Self::Nvenc
                | Self::Qsv
                | Self::Vaapi
                | Self::Amf
                | Self::VideoToolbox
                | Self::MediaFoundation
        )
    }
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn vaapi_peer_encoder(name: &str) -> Option<&'static str> {
    match name {
        "h264_qsv" => Some("h264_vaapi"),
        "hevc_qsv" => Some("hevc_vaapi"),
        "av1_qsv" => Some("av1_vaapi"),
        _ => None,
    }
}

/// Standardized 1080p30 target and ceiling bitrate budgets (Mbps) for one codec.
///
/// Resolution scaling (`(w*h)/(1920*1080)` clamped to `0.5x..=8x`), sublinear
/// frame-rate scaling (`(fps/30)^0.55` clamped to `0.5x..=4x`), and 10-bit HDR
/// headroom (`1.20x`) derive from these baselines in [`super::options::scale_bitrate_mbps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CodecBitrateBudget {
    pub(super) codec: Codec,
    /// `(target_mbps, maxrate_mbps)` at 1080p30 for `QualityPreset::Fast`.
    pub(super) fast: (u32, u32),
    /// `(target_mbps, maxrate_mbps)` at 1080p30 for `QualityPreset::Balanced`.
    pub(super) balanced: (u32, u32),
    /// `(target_mbps, maxrate_mbps)` at 1080p30 for `QualityPreset::High`.
    pub(super) high: (u32, u32),
}

impl CodecBitrateBudget {
    pub(super) const fn for_codec(codec: Codec) -> Self {
        match codec {
            Codec::H264 => Self {
                codec: Codec::H264,
                fast: (8, 12),
                balanced: (12, 18),
                high: (20, 30),
            },
            Codec::HEVC => Self {
                codec: Codec::HEVC,
                fast: (6, 10),
                balanced: (9, 14),
                high: (15, 22),
            },
            Codec::AV1 => Self {
                codec: Codec::AV1,
                fast: (5, 8),
                balanced: (7, 11),
                high: (12, 18),
            },
        }
    }

    pub(super) const fn tier(self, preset: crate::output::QualityPreset) -> (u32, u32) {
        match preset {
            crate::output::QualityPreset::Fast => self.fast,
            crate::output::QualityPreset::Balanced => self.balanced,
            crate::output::QualityPreset::High => self.high,
        }
    }
}

/// Complete table of 1080p30 codec bitrate budgets exported to documentation.
#[cfg(test)]
pub(super) const ALL_BITRATE_BUDGETS: &[CodecBitrateBudget] = &[
    CodecBitrateBudget::for_codec(Codec::H264),
    CodecBitrateBudget::for_codec(Codec::HEVC),
    CodecBitrateBudget::for_codec(Codec::AV1),
];

/// Declarative B-frame reordering policy for an encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BFramePolicy {
    /// Enable up to `n` consecutive B-frames for offline local non-streaming,
    /// non-fragmented file exports; enforce `bf=0` for live/low-latency delivery.
    Offline(u32),
    /// Codec manages internal reordering / alt-ref frames (AV1); do not emit `bf`.
    CodecManaged,
    /// Always emit `bf=0` (driver or surface-pool constraints).
    Disabled,
}

impl BFramePolicy {
    /// Effective `bf` option value for a given delivery mode (`None` = omit option).
    pub(super) const fn effective_bf(self, allow_offline_b_frames: bool) -> Option<u32> {
        match self {
            Self::Offline(n) if allow_offline_b_frames => Some(n),
            Self::Offline(_) | Self::Disabled => Some(0),
            Self::CodecManaged => None,
        }
    }

    #[cfg(test)]
    pub(super) fn label(self) -> String {
        match self {
            Self::Offline(n) => format!("offline({n})"),
            Self::CodecManaged => "codec-managed".to_string(),
            Self::Disabled => "disabled".to_string(),
        }
    }
}

/// Per-tier NVENC VBR parameters (bitrates come from [`CodecBitrateBudget`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct NvencTier {
    pub(super) preset: &'static str,
    pub(super) cq: u8,
}

/// Per-tier preset + CRF parameters for software CRF encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SoftwareCrfTier {
    pub(super) preset: &'static str,
    pub(super) crf: u8,
}

/// Per-tier CRF + `cpu-used` parameters for `libaom-av1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AomTier {
    pub(super) crf: u8,
    pub(super) cpu_used: &'static str,
}

/// Declarative mapping from [`Quality`] to FFmpeg encoder options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum QualityModel {
    /// NVENC VBR with resolution/FPS/bit-depth-scaled target bitrate, `maxrate`, and `bufsize`.
    NvencVbr {
        fast: NvencTier,
        balanced: NvencTier,
        high: NvencTier,
        profile: Option<&'static str>,
        spatial_aq: bool,
        temporal_aq: bool,
    },
    /// Intel QuickSync `global_quality` with per-tier speed presets.
    Qsv {
        fast_gq: u8,
        balanced_gq: u8,
        high_gq: u8,
        profile: Option<&'static str>,
    },
    /// Apple VideoToolbox `global_quality` paired with scaled `maxrate` and `bufsize`.
    VideoToolbox {
        fast_quality: u8,
        balanced_quality: u8,
        high_quality: u8,
        profile: &'static str,
    },
    /// VAAPI constant-quality (`qp` for H.264/HEVC, `rc_mode=CQP` + `global_quality` for AV1).
    VaapiQp {
        fast_qp: u8,
        balanced_qp: u8,
        high_qp: u8,
        use_global_quality: bool,
        profile: Option<&'static str>,
    },
    /// AMD AMF constant-QP (`rc=cqp`, `qp_i`, `qp_p`, and tier-mapped `quality` speed preset).
    AmfCqp {
        fast_qp: u8,
        balanced_qp: u8,
        high_qp: u8,
    },
    /// Windows MediaFoundation (`rate_control=quality`, `quality`, and
    /// scaled `b` from [`CodecBitrateBudget`] for MFTs that require a positive
    /// average bitrate or fall back to VBR/CBR).
    MediaFoundation {
        fast_quality: u8,
        balanced_quality: u8,
        high_quality: u8,
    },
    /// Software CRF + `preset` encoder (`libx264`, `libx265`, `libsvtav1`).
    SoftwareCrf {
        fast: SoftwareCrfTier,
        balanced: SoftwareCrfTier,
        high: SoftwareCrfTier,
        profile: Option<&'static str>,
        integer_crf: bool,
        tegra_thread_cap: bool,
    },
    /// `libaom-av1` CRF (`b=0`) + `cpu-used` + `row-mt=1`.
    SoftwareAomCrf {
        fast: AomTier,
        balanced: AomTier,
        high: AomTier,
    },
    /// Driver-managed quality defaults with no portable constant-quality control.
    DriverDefault,
}

impl QualityModel {
    /// Whether this encoder supports normalized numeric quality (`Quality::Value(0..=100)`).
    pub(super) const fn supports_numeric_quality(self) -> bool {
        !matches!(self, Self::DriverDefault)
    }
}

/// Declarative specification of a known FFmpeg video encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EncoderSpec {
    pub(crate) name: &'static str,
    pub(crate) codec: Codec,
    pub(crate) family: EncoderFamily,
    pub(super) staging: StagingMode,
    pub(super) quality_model: QualityModel,
    pub(super) b_frames: BFramePolicy,
    /// Maximum supported output width in pixels.
    pub(crate) max_width: u32,
    /// Maximum supported output height in pixels.
    pub(crate) max_height: u32,
}

impl EncoderSpec {
    pub(crate) const fn is_hardware(&self) -> bool {
        self.family.is_hardware()
    }

    pub(super) const fn max_dimensions(&self) -> (u32, u32) {
        (self.max_width, self.max_height)
    }

    pub(super) fn auto_candidate_allowed(&self, bit_depth: BitDepth) -> bool {
        self.family.auto_candidate_allowed(self.name, bit_depth)
    }

    pub(crate) fn staging_for(&self, bit_depth: BitDepth) -> Option<StagingMode> {
        if bit_depth == BitDepth::Eight {
            return Some(self.staging);
        }
        if self.codec != Codec::HEVC {
            return None;
        }
        match self.family {
            EncoderFamily::Nvenc
            | EncoderFamily::Qsv
            | EncoderFamily::VideoToolbox
            | EncoderFamily::Amf => Some(StagingMode::P010),
            EncoderFamily::Vaapi => Some(StagingMode::VaapiSurface(BitDepth::Ten)),
            EncoderFamily::Software => Some(StagingMode::Yuv420p10),
            EncoderFamily::V4l2M2m | EncoderFamily::MediaCodec | EncoderFamily::MediaFoundation => {
                None
            }
        }
    }
}

/// Complete encoder preference catalog across all supported codecs.
///
/// Within each codec, entries are ordered in strict selection preference:
/// NVIDIA (NVENC), Intel (QSV), Apple (VideoToolbox), AMD (AMF/VAAPI),
/// embedded Linux (V4L2 M2M), Android (MediaCodec), Windows fallback (MF),
/// and software encoders last.
pub(crate) const ALL_ENCODERS: &[EncoderSpec] = &[
    // ── H.264 ────────────────────────────────────────────────────────────
    EncoderSpec {
        name: "h264_nvenc",
        codec: Codec::H264,
        family: EncoderFamily::Nvenc,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::NvencVbr {
            fast: NvencTier {
                preset: "p3",
                cq: 28,
            },
            balanced: NvencTier {
                preset: "p4",
                cq: 23,
            },
            high: NvencTier {
                preset: "p5",
                cq: 19,
            },
            profile: Some("high"),
            spatial_aq: true,
            temporal_aq: true,
        },
        b_frames: BFramePolicy::Offline(2),
        max_width: 4096,
        max_height: 4096,
    },
    EncoderSpec {
        name: "h264_qsv",
        codec: Codec::H264,
        family: EncoderFamily::Qsv,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::Qsv {
            fast_gq: 28,
            balanced_gq: 23,
            high_gq: 19,
            profile: Some("high"),
        },
        b_frames: BFramePolicy::Offline(2),
        max_width: 4096,
        max_height: 4096,
    },
    EncoderSpec {
        name: "h264_videotoolbox",
        codec: Codec::H264,
        family: EncoderFamily::VideoToolbox,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::VideoToolbox {
            fast_quality: 50,
            balanced_quality: 60,
            high_quality: 75,
            profile: "high",
        },
        b_frames: BFramePolicy::Offline(2),
        max_width: 4096,
        max_height: 4096,
    },
    EncoderSpec {
        name: "h264_amf",
        codec: Codec::H264,
        family: EncoderFamily::Amf,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::AmfCqp {
            fast_qp: 28,
            balanced_qp: 23,
            high_qp: 19,
        },
        b_frames: BFramePolicy::Disabled,
        max_width: 4096,
        max_height: 4096,
    },
    EncoderSpec {
        name: "h264_vaapi",
        codec: Codec::H264,
        family: EncoderFamily::Vaapi,
        staging: StagingMode::VaapiSurface(BitDepth::Eight),
        quality_model: QualityModel::VaapiQp {
            fast_qp: 28,
            balanced_qp: 23,
            high_qp: 19,
            use_global_quality: false,
            profile: Some("high"),
        },
        b_frames: BFramePolicy::Disabled,
        max_width: 4096,
        max_height: 4096,
    },
    EncoderSpec {
        name: "h264_v4l2m2m",
        codec: Codec::H264,
        family: EncoderFamily::V4l2M2m,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::DriverDefault,
        b_frames: BFramePolicy::Disabled,
        max_width: 4096,
        max_height: 2304,
    },
    EncoderSpec {
        name: "h264_mediacodec",
        codec: Codec::H264,
        family: EncoderFamily::MediaCodec,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::DriverDefault,
        b_frames: BFramePolicy::Disabled,
        max_width: 4096,
        max_height: 2304,
    },
    EncoderSpec {
        name: "h264_mf",
        codec: Codec::H264,
        family: EncoderFamily::MediaFoundation,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::MediaFoundation {
            fast_quality: 60,
            balanced_quality: 75,
            high_quality: 85,
        },
        b_frames: BFramePolicy::Disabled,
        max_width: 4096,
        max_height: 2304,
    },
    EncoderSpec {
        name: "libx264",
        codec: Codec::H264,
        family: EncoderFamily::Software,
        staging: StagingMode::Yuv420p,
        quality_model: QualityModel::SoftwareCrf {
            fast: SoftwareCrfTier {
                preset: "veryfast",
                crf: 26,
            },
            balanced: SoftwareCrfTier {
                preset: "faster",
                crf: 23,
            },
            high: SoftwareCrfTier {
                preset: "fast",
                crf: 19,
            },
            profile: Some("high"),
            integer_crf: false,
            tegra_thread_cap: true,
        },
        b_frames: BFramePolicy::Offline(2),
        max_width: 4096,
        max_height: 4096,
    },
    // ── HEVC ─────────────────────────────────────────────────────────────
    EncoderSpec {
        name: "hevc_nvenc",
        codec: Codec::HEVC,
        family: EncoderFamily::Nvenc,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::NvencVbr {
            fast: NvencTier {
                preset: "p3",
                cq: 28,
            },
            balanced: NvencTier {
                preset: "p4",
                cq: 23,
            },
            high: NvencTier {
                preset: "p5",
                cq: 19,
            },
            profile: Some("main"),
            spatial_aq: true,
            temporal_aq: true,
        },
        b_frames: BFramePolicy::Offline(2),
        max_width: 8192,
        max_height: 8192,
    },
    EncoderSpec {
        name: "hevc_qsv",
        codec: Codec::HEVC,
        family: EncoderFamily::Qsv,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::Qsv {
            fast_gq: 28,
            balanced_gq: 23,
            high_gq: 19,
            profile: None,
        },
        b_frames: BFramePolicy::Offline(2),
        max_width: 8192,
        max_height: 8192,
    },
    EncoderSpec {
        name: "hevc_videotoolbox",
        codec: Codec::HEVC,
        family: EncoderFamily::VideoToolbox,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::VideoToolbox {
            fast_quality: 50,
            balanced_quality: 60,
            high_quality: 75,
            profile: "main",
        },
        b_frames: BFramePolicy::Offline(2),
        max_width: 8192,
        max_height: 4320,
    },
    EncoderSpec {
        name: "hevc_amf",
        codec: Codec::HEVC,
        family: EncoderFamily::Amf,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::AmfCqp {
            fast_qp: 28,
            balanced_qp: 23,
            high_qp: 19,
        },
        b_frames: BFramePolicy::Disabled,
        max_width: 8192,
        max_height: 4320,
    },
    EncoderSpec {
        name: "hevc_vaapi",
        codec: Codec::HEVC,
        family: EncoderFamily::Vaapi,
        staging: StagingMode::VaapiSurface(BitDepth::Eight),
        quality_model: QualityModel::VaapiQp {
            fast_qp: 28,
            balanced_qp: 23,
            high_qp: 19,
            use_global_quality: false,
            profile: None,
        },
        b_frames: BFramePolicy::Disabled,
        max_width: 8192,
        max_height: 8192,
    },
    EncoderSpec {
        name: "hevc_v4l2m2m",
        codec: Codec::HEVC,
        family: EncoderFamily::V4l2M2m,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::DriverDefault,
        b_frames: BFramePolicy::Disabled,
        max_width: 4096,
        max_height: 2160,
    },
    EncoderSpec {
        name: "hevc_mediacodec",
        codec: Codec::HEVC,
        family: EncoderFamily::MediaCodec,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::DriverDefault,
        b_frames: BFramePolicy::Disabled,
        max_width: 4096,
        max_height: 2160,
    },
    EncoderSpec {
        name: "hevc_mf",
        codec: Codec::HEVC,
        family: EncoderFamily::MediaFoundation,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::MediaFoundation {
            fast_quality: 60,
            balanced_quality: 75,
            high_quality: 85,
        },
        b_frames: BFramePolicy::Disabled,
        max_width: 8192,
        max_height: 4320,
    },
    EncoderSpec {
        name: "libx265",
        codec: Codec::HEVC,
        family: EncoderFamily::Software,
        staging: StagingMode::Yuv420p,
        quality_model: QualityModel::SoftwareCrf {
            fast: SoftwareCrfTier {
                preset: "veryfast",
                crf: 28,
            },
            balanced: SoftwareCrfTier {
                preset: "fast",
                crf: 25,
            },
            high: SoftwareCrfTier {
                preset: "medium",
                crf: 21,
            },
            profile: Some("main"),
            integer_crf: false,
            tegra_thread_cap: false,
        },
        b_frames: BFramePolicy::Offline(2),
        max_width: 8192,
        max_height: 8192,
    },
    // ── AV1 ──────────────────────────────────────────────────────────────
    EncoderSpec {
        name: "av1_nvenc",
        codec: Codec::AV1,
        family: EncoderFamily::Nvenc,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::NvencVbr {
            fast: NvencTier {
                preset: "p3",
                cq: 32,
            },
            balanced: NvencTier {
                preset: "p4",
                cq: 27,
            },
            high: NvencTier {
                preset: "p5",
                cq: 22,
            },
            profile: None,
            spatial_aq: true,
            temporal_aq: false,
        },
        b_frames: BFramePolicy::CodecManaged,
        max_width: 8192,
        max_height: 8192,
    },
    EncoderSpec {
        name: "av1_qsv",
        codec: Codec::AV1,
        family: EncoderFamily::Qsv,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::Qsv {
            fast_gq: 32,
            balanced_gq: 27,
            high_gq: 22,
            profile: None,
        },
        b_frames: BFramePolicy::CodecManaged,
        max_width: 8192,
        max_height: 8192,
    },
    EncoderSpec {
        name: "av1_amf",
        codec: Codec::AV1,
        family: EncoderFamily::Amf,
        staging: StagingMode::Nv12,
        quality_model: QualityModel::AmfCqp {
            fast_qp: 32,
            balanced_qp: 27,
            high_qp: 22,
        },
        b_frames: BFramePolicy::CodecManaged,
        max_width: 8192,
        max_height: 4320,
    },
    EncoderSpec {
        name: "av1_vaapi",
        codec: Codec::AV1,
        family: EncoderFamily::Vaapi,
        staging: StagingMode::VaapiSurface(BitDepth::Eight),
        quality_model: QualityModel::VaapiQp {
            fast_qp: 140,
            balanced_qp: 120,
            high_qp: 100,
            use_global_quality: true,
            profile: None,
        },
        b_frames: BFramePolicy::CodecManaged,
        max_width: 8192,
        max_height: 8192,
    },
    EncoderSpec {
        name: "libsvtav1",
        codec: Codec::AV1,
        family: EncoderFamily::Software,
        staging: StagingMode::Yuv420p,
        quality_model: QualityModel::SoftwareCrf {
            fast: SoftwareCrfTier {
                preset: "10",
                crf: 35,
            },
            balanced: SoftwareCrfTier {
                preset: "7",
                crf: 30,
            },
            high: SoftwareCrfTier {
                preset: "4",
                crf: 25,
            },
            profile: None,
            integer_crf: true,
            tegra_thread_cap: false,
        },
        b_frames: BFramePolicy::CodecManaged,
        max_width: 8192,
        max_height: 4320,
    },
    EncoderSpec {
        name: "libaom-av1",
        codec: Codec::AV1,
        family: EncoderFamily::Software,
        staging: StagingMode::Yuv420p,
        quality_model: QualityModel::SoftwareAomCrf {
            fast: AomTier {
                crf: 35,
                cpu_used: "8",
            },
            balanced: AomTier {
                crf: 30,
                cpu_used: "6",
            },
            high: AomTier {
                crf: 25,
                cpu_used: "4",
            },
        },
        b_frames: BFramePolicy::CodecManaged,
        max_width: 8192,
        max_height: 8192,
    },
];

/// Look up a catalog specification by FFmpeg encoder name.
pub(super) fn find_encoder_spec(name: &str) -> Option<&'static EncoderSpec> {
    ALL_ENCODERS.iter().find(|spec| spec.name == name)
}

/// Maximum supported `(width, height)` for an encoder name, falling back to
/// conservative codec limits for custom user-supplied encoder names.
pub(super) fn max_dimensions(name: &str, codec: Codec) -> (u32, u32) {
    if let Some(spec) = find_encoder_spec(name) {
        return spec.max_dimensions();
    }
    match codec {
        Codec::H264 => (4096, 4096),
        Codec::HEVC | Codec::AV1 => (8192, 8192),
    }
}

/// Iterate over known encoder specs for `codec` in preference order.
pub(super) fn specs_for_codec(codec: Codec) -> impl Iterator<Item = &'static EncoderSpec> {
    ALL_ENCODERS.iter().filter(move |spec| spec.codec == codec)
}

/// Validate device and numeric-quality selections against a candidate encoder.
///
/// Uses [`EncoderSpec`] for catalog entries and falls back to backend suffix
/// matching for custom user-supplied `encoder_name`s.
pub(super) fn validate_selection(name: &str, config: &EncoderConfig) -> Result<(), EncodeError> {
    let spec = find_encoder_spec(name);
    let family = spec
        .map(|s| s.family)
        .or_else(|| EncoderFamily::from_suffix(name))
        .unwrap_or(EncoderFamily::Software);

    if let Some(device) = &config.device {
        family.validate_device(name, device)?;
    }

    if matches!(config.quality, Quality::Value(_)) {
        let supports_numeric = match spec {
            Some(spec) => spec.quality_model.supports_numeric_quality(),
            None => family.supports_numeric_quality_fallback(),
        };
        if !supports_numeric {
            return Err(EncodeError::InvalidConfig(format!(
                "quality selection is not supported by {name}"
            )));
        }
    }

    Ok(())
}
