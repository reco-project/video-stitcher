//! Declarative encoder catalog, platform filtering, and selection validation.
//!
//! Each supported FFmpeg video encoder is described once in [`ALL_ENCODERS`]
//! with its codec, hardware family, CPU/GPU staging path, and quality model.

extern crate ffmpeg_next as ffmpeg;

use ffmpeg::codec;
use ffmpeg::format::Pixel;

use super::{EncodeError, EncoderConfig};
use crate::output::{BitDepth, Codec, Quality, QualityPreset};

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

impl QualityPreset {
    pub(super) const fn index(self) -> usize {
        match self {
            Self::Fast => 0,
            Self::Balanced => 1,
            Self::High => 2,
        }
    }
}

/// How CPU frames are staged and delivered to an FFmpeg video encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StagingMode {
    Nv12,
    Yuv420p,
    P010,
    Yuv420p10,
    VaapiSurface(BitDepth),
}

impl StagingMode {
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

    pub(super) const fn encoder_pixel_format(self) -> Pixel {
        match self {
            Self::VaapiSurface(_) => Pixel::VAAPI,
            _ => self.staging_pixel_format(),
        }
    }

    pub(super) const fn staging_pixel_format(self) -> Pixel {
        match self {
            Self::Nv12 | Self::VaapiSurface(BitDepth::Eight) => Pixel::NV12,
            Self::Yuv420p => Pixel::YUV420P,
            Self::P010 | Self::VaapiSurface(BitDepth::Ten) => Pixel::P010LE,
            Self::Yuv420p10 => Pixel::YUV420P10LE,
        }
    }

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

    pub(crate) const fn is_hardware(self) -> bool {
        !matches!(self, Self::Software)
    }

    pub(super) fn from_suffix(name: &str) -> Option<Self> {
        const SUFFIXES: &[(&str, EncoderFamily)] = &[
            ("_nvenc", EncoderFamily::Nvenc),
            ("_qsv", EncoderFamily::Qsv),
            ("_videotoolbox", EncoderFamily::VideoToolbox),
            ("_amf", EncoderFamily::Amf),
            ("_vaapi", EncoderFamily::Vaapi),
            ("_v4l2m2m", EncoderFamily::V4l2M2m),
            ("_mediacodec", EncoderFamily::MediaCodec),
            ("_mf", EncoderFamily::MediaFoundation),
        ];
        SUFFIXES
            .iter()
            .find_map(|&(suffix, family)| name.ends_with(suffix).then_some(family))
    }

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
                        && ffmpeg::encoder::find_by_name(vaapi_name).is_some()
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
            Self::Amf => cfg!(target_os = "windows"),
            // Windows HEVC MediaFoundation MFTs can pass `avcodec_open2` and abort on
            // frame 0 with `E_FAIL (0x80004005)` across rate-control modes; keep `hevc_mf`
            // selectable via explicit `--encoder hevc_mf` so auto HEVC falls back to
            // `libx265` when vendor hardware encoders fail.
            Self::MediaFoundation => {
                cfg!(target_os = "windows") && media_foundation_auto_allowed(name)
            }
            Self::Vaapi | Self::V4l2M2m => cfg!(target_os = "linux"),
            Self::MediaCodec => cfg!(target_os = "android"),
            Self::Software => true,
        }
    }

    pub(super) fn validate_device(self, name: &str, device: &str) -> Result<(), EncodeError> {
        if device.is_empty() || device.contains('\0') {
            return Err(EncodeError::InvalidConfig(
                "device must be nonempty and contain no NUL bytes".into(),
            ));
        }
        match self {
            Self::Nvenc if device.parse::<u32>().is_err() => Err(EncodeError::InvalidConfig(
                "NVENC device must be a nonnegative GPU index".into(),
            )),
            Self::Nvenc | Self::Vaapi => Ok(()),
            _ => Err(EncodeError::InvalidConfig(format!(
                "explicit device selection is not supported for {name}"
            ))),
        }
    }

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

pub(super) fn media_foundation_auto_allowed(name: &str) -> bool {
    name != "hevc_mf"
}

/// Standardized 1080p30 `[fast, balanced, high]` `(target_mbps, maxrate_mbps)` budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CodecBitrateBudget {
    pub(super) codec: Codec,
    pub(super) tiers: [(u32, u32); 3],
}

impl CodecBitrateBudget {
    pub(super) const fn for_codec(codec: Codec) -> Self {
        let tiers = match codec {
            Codec::H264 => [(8, 12), (12, 18), (20, 30)],
            Codec::HEVC => [(6, 10), (9, 14), (15, 22)],
            Codec::AV1 => [(5, 8), (7, 11), (12, 18)],
        };
        Self { codec, tiers }
    }

    pub(super) const fn tier(self, preset: QualityPreset) -> (u32, u32) {
        self.tiers[preset.index()]
    }
}

#[cfg(test)]
pub(super) const ALL_BITRATE_BUDGETS: &[CodecBitrateBudget] = &[
    CodecBitrateBudget::for_codec(Codec::H264),
    CodecBitrateBudget::for_codec(Codec::HEVC),
    CodecBitrateBudget::for_codec(Codec::AV1),
];

/// Declarative B-frame reordering policy for an encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BFramePolicy {
    /// Up to `n` B-frames on offline exports; `bf=0` on live/low-latency outputs.
    Offline(u32),
    /// Codec manages internal reordering offline (omit `bf`), with `bf=0` on
    /// live/low-latency outputs or open-time fallback (e.g. short GOP on hardware AV1).
    OfflineCodecManaged,
    /// Codec manages internal reordering natively (software AV1); always omit `bf`.
    CodecManaged,
    /// Always emit `bf=0`.
    Disabled,
}

impl BFramePolicy {
    pub(super) const fn effective_bf(self, allow_offline_b_frames: bool) -> Option<u32> {
        match self {
            Self::Offline(n) if allow_offline_b_frames => Some(n),
            Self::Offline(_) | Self::Disabled => Some(0),
            Self::OfflineCodecManaged if allow_offline_b_frames => None,
            Self::OfflineCodecManaged => Some(0),
            Self::CodecManaged => None,
        }
    }

    pub(super) const fn can_retry_without_bf(self, allow_offline_b_frames: bool) -> bool {
        allow_offline_b_frames
            && match self {
                Self::Offline(n) => n > 0,
                Self::OfflineCodecManaged => true,
                Self::CodecManaged | Self::Disabled => false,
            }
    }

    #[cfg(test)]
    pub(super) fn label(self) -> String {
        match self {
            Self::Offline(n) => format!("offline({n})"),
            Self::OfflineCodecManaged => "offline(codec-managed)".into(),
            Self::CodecManaged => "codec-managed".into(),
            Self::Disabled => "disabled".into(),
        }
    }
}

/// Declarative mapping from [`Quality`] to FFmpeg encoder options.
///
/// Array fields are ordered `[Fast, Balanced, High]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum QualityModel {
    NvencVbr {
        cq: [u8; 3],
        presets: [&'static str; 3],
        profile: Option<&'static str>,
        spatial_aq: bool,
        temporal_aq: bool,
    },
    Qsv {
        gq: [u8; 3],
        profile: Option<&'static str>,
    },
    VideoToolbox {
        quality: [u8; 3],
        profile: &'static str,
    },
    VaapiQp {
        qp: [u8; 3],
        use_global_quality: bool,
        profile: Option<&'static str>,
    },
    AmfCqp {
        qp: [u8; 3],
    },
    MediaFoundation {
        quality: [u8; 3],
    },
    SoftwareCrf {
        crf: [u8; 3],
        presets: [&'static str; 3],
        profile: Option<&'static str>,
        integer_crf: bool,
        tegra_thread_cap: bool,
    },
    SoftwareAomCrf {
        crf: [u8; 3],
        cpu_used: [&'static str; 3],
    },
    DriverDefault,
}

impl QualityModel {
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
    pub(crate) max_width: u32,
    pub(crate) max_height: u32,
}

impl EncoderSpec {
    const fn new(
        name: &'static str,
        codec: Codec,
        family: EncoderFamily,
        staging: StagingMode,
        quality_model: QualityModel,
        b_frames: BFramePolicy,
        max_dims: (u32, u32),
    ) -> Self {
        Self {
            name,
            codec,
            family,
            staging,
            quality_model,
            b_frames,
            max_width: max_dims.0,
            max_height: max_dims.1,
        }
    }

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

const NVENC_PRESETS: [&str; 3] = ["p3", "p4", "p5"];
const H264_HEVC_CQ: [u8; 3] = [28, 23, 19];
const AV1_CQ: [u8; 3] = [32, 27, 22];
const VT_QUALITY: [u8; 3] = [50, 60, 75];
const MF_QUALITY: [u8; 3] = [60, 75, 85];

/// Complete encoder preference catalog across all supported codecs.
///
/// Within each codec, entries are ordered in strict selection preference:
/// NVIDIA (NVENC), Intel (QSV), Apple (VideoToolbox), AMD (AMF/VAAPI),
/// embedded Linux (V4L2 M2M), Android (MediaCodec), Windows fallback (MF),
/// and software encoders last.
pub(crate) const ALL_ENCODERS: &[EncoderSpec] = &[
    // H.264
    EncoderSpec::new(
        "h264_nvenc",
        Codec::H264,
        EncoderFamily::Nvenc,
        StagingMode::Nv12,
        QualityModel::NvencVbr {
            cq: H264_HEVC_CQ,
            presets: NVENC_PRESETS,
            profile: Some("high"),
            spatial_aq: true,
            temporal_aq: true,
        },
        BFramePolicy::Offline(2),
        (4096, 4096),
    ),
    EncoderSpec::new(
        "h264_qsv",
        Codec::H264,
        EncoderFamily::Qsv,
        StagingMode::Nv12,
        QualityModel::Qsv {
            gq: H264_HEVC_CQ,
            profile: Some("high"),
        },
        BFramePolicy::Offline(2),
        (4096, 4096),
    ),
    EncoderSpec::new(
        "h264_videotoolbox",
        Codec::H264,
        EncoderFamily::VideoToolbox,
        StagingMode::Nv12,
        QualityModel::VideoToolbox {
            quality: VT_QUALITY,
            profile: "high",
        },
        // Apple VideoToolbox H.264 emits packets with PTS < DTS upstream of muxing when
        // B-frames are enabled (verified with standalone FFmpeg `-debug_ts` on Apple
        // Silicon); HEVC VideoToolbox does not exhibit this bug and keeps Offline(2).
        BFramePolicy::Disabled,
        (4096, 4096),
    ),
    EncoderSpec::new(
        "h264_amf",
        Codec::H264,
        EncoderFamily::Amf,
        StagingMode::Nv12,
        QualityModel::AmfCqp { qp: H264_HEVC_CQ },
        BFramePolicy::Disabled,
        (4096, 4096),
    ),
    EncoderSpec::new(
        "h264_vaapi",
        Codec::H264,
        EncoderFamily::Vaapi,
        StagingMode::VaapiSurface(BitDepth::Eight),
        QualityModel::VaapiQp {
            qp: H264_HEVC_CQ,
            use_global_quality: false,
            profile: Some("high"),
        },
        BFramePolicy::Disabled,
        (4096, 4096),
    ),
    EncoderSpec::new(
        "h264_v4l2m2m",
        Codec::H264,
        EncoderFamily::V4l2M2m,
        StagingMode::Nv12,
        QualityModel::DriverDefault,
        BFramePolicy::Disabled,
        (4096, 2304),
    ),
    EncoderSpec::new(
        "h264_mediacodec",
        Codec::H264,
        EncoderFamily::MediaCodec,
        StagingMode::Nv12,
        QualityModel::DriverDefault,
        BFramePolicy::Disabled,
        (4096, 2304),
    ),
    EncoderSpec::new(
        "h264_mf",
        Codec::H264,
        EncoderFamily::MediaFoundation,
        StagingMode::Nv12,
        QualityModel::MediaFoundation {
            quality: MF_QUALITY,
        },
        BFramePolicy::Disabled,
        (4096, 2304),
    ),
    EncoderSpec::new(
        "libx264",
        Codec::H264,
        EncoderFamily::Software,
        StagingMode::Yuv420p,
        QualityModel::SoftwareCrf {
            crf: [26, 23, 19],
            presets: ["veryfast", "faster", "fast"],
            profile: Some("high"),
            integer_crf: false,
            tegra_thread_cap: true,
        },
        BFramePolicy::Offline(2),
        (4096, 4096),
    ),
    // HEVC
    EncoderSpec::new(
        "hevc_nvenc",
        Codec::HEVC,
        EncoderFamily::Nvenc,
        StagingMode::Nv12,
        QualityModel::NvencVbr {
            cq: H264_HEVC_CQ,
            presets: NVENC_PRESETS,
            profile: Some("main"),
            spatial_aq: true,
            temporal_aq: true,
        },
        BFramePolicy::Offline(2),
        (8192, 8192),
    ),
    EncoderSpec::new(
        "hevc_qsv",
        Codec::HEVC,
        EncoderFamily::Qsv,
        StagingMode::Nv12,
        QualityModel::Qsv {
            gq: H264_HEVC_CQ,
            profile: None,
        },
        BFramePolicy::Offline(2),
        (8192, 8192),
    ),
    EncoderSpec::new(
        "hevc_videotoolbox",
        Codec::HEVC,
        EncoderFamily::VideoToolbox,
        StagingMode::Nv12,
        QualityModel::VideoToolbox {
            quality: VT_QUALITY,
            profile: "main",
        },
        BFramePolicy::Offline(2),
        (8192, 4320),
    ),
    EncoderSpec::new(
        "hevc_amf",
        Codec::HEVC,
        EncoderFamily::Amf,
        StagingMode::Nv12,
        QualityModel::AmfCqp { qp: H264_HEVC_CQ },
        BFramePolicy::Disabled,
        (8192, 4320),
    ),
    EncoderSpec::new(
        "hevc_vaapi",
        Codec::HEVC,
        EncoderFamily::Vaapi,
        StagingMode::VaapiSurface(BitDepth::Eight),
        QualityModel::VaapiQp {
            qp: H264_HEVC_CQ,
            use_global_quality: false,
            profile: None,
        },
        BFramePolicy::Disabled,
        (8192, 8192),
    ),
    EncoderSpec::new(
        "hevc_v4l2m2m",
        Codec::HEVC,
        EncoderFamily::V4l2M2m,
        StagingMode::Nv12,
        QualityModel::DriverDefault,
        BFramePolicy::Disabled,
        (4096, 2160),
    ),
    EncoderSpec::new(
        "hevc_mediacodec",
        Codec::HEVC,
        EncoderFamily::MediaCodec,
        StagingMode::Nv12,
        QualityModel::DriverDefault,
        BFramePolicy::Disabled,
        (4096, 2160),
    ),
    EncoderSpec::new(
        "hevc_mf",
        Codec::HEVC,
        EncoderFamily::MediaFoundation,
        StagingMode::Nv12,
        QualityModel::MediaFoundation {
            quality: MF_QUALITY,
        },
        BFramePolicy::Disabled,
        (8192, 4320),
    ),
    EncoderSpec::new(
        "libx265",
        Codec::HEVC,
        EncoderFamily::Software,
        StagingMode::Yuv420p,
        QualityModel::SoftwareCrf {
            crf: [28, 25, 21],
            presets: ["veryfast", "fast", "medium"],
            profile: Some("main"),
            integer_crf: false,
            tegra_thread_cap: false,
        },
        BFramePolicy::Offline(2),
        (8192, 8192),
    ),
    // AV1
    EncoderSpec::new(
        "av1_nvenc",
        Codec::AV1,
        EncoderFamily::Nvenc,
        StagingMode::Nv12,
        QualityModel::NvencVbr {
            cq: AV1_CQ,
            presets: NVENC_PRESETS,
            profile: None,
            spatial_aq: true,
            temporal_aq: false,
        },
        BFramePolicy::OfflineCodecManaged,
        (8192, 8192),
    ),
    EncoderSpec::new(
        "av1_qsv",
        Codec::AV1,
        EncoderFamily::Qsv,
        StagingMode::Nv12,
        QualityModel::Qsv {
            gq: AV1_CQ,
            profile: None,
        },
        BFramePolicy::OfflineCodecManaged,
        (8192, 8192),
    ),
    EncoderSpec::new(
        "av1_amf",
        Codec::AV1,
        EncoderFamily::Amf,
        StagingMode::Nv12,
        QualityModel::AmfCqp { qp: AV1_CQ },
        BFramePolicy::OfflineCodecManaged,
        (8192, 4320),
    ),
    EncoderSpec::new(
        "av1_vaapi",
        Codec::AV1,
        EncoderFamily::Vaapi,
        StagingMode::VaapiSurface(BitDepth::Eight),
        QualityModel::VaapiQp {
            qp: [140, 120, 100],
            use_global_quality: true,
            profile: None,
        },
        BFramePolicy::OfflineCodecManaged,
        (8192, 8192),
    ),
    EncoderSpec::new(
        "libsvtav1",
        Codec::AV1,
        EncoderFamily::Software,
        StagingMode::Yuv420p,
        QualityModel::SoftwareCrf {
            crf: [35, 30, 25],
            presets: ["10", "7", "4"],
            profile: None,
            integer_crf: true,
            tegra_thread_cap: false,
        },
        BFramePolicy::CodecManaged,
        (8192, 4320),
    ),
    EncoderSpec::new(
        "libaom-av1",
        Codec::AV1,
        EncoderFamily::Software,
        StagingMode::Yuv420p,
        QualityModel::SoftwareAomCrf {
            crf: [35, 30, 25],
            cpu_used: ["8", "6", "4"],
        },
        BFramePolicy::CodecManaged,
        (8192, 8192),
    ),
];

pub(super) fn find_encoder_spec(name: &str) -> Option<&'static EncoderSpec> {
    ALL_ENCODERS.iter().find(|spec| spec.name == name)
}

pub(super) fn max_dimensions(name: &str, codec: Codec) -> (u32, u32) {
    if let Some(spec) = find_encoder_spec(name) {
        return spec.max_dimensions();
    }
    match codec {
        Codec::H264 => (4096, 4096),
        Codec::HEVC | Codec::AV1 => (8192, 8192),
    }
}

pub(super) fn specs_for_codec(codec: Codec) -> impl Iterator<Item = &'static EncoderSpec> {
    ALL_ENCODERS.iter().filter(move |spec| spec.codec == codec)
}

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
