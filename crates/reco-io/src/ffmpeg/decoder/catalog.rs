//! Declarative catalog of FFmpeg hardware decode paths and zero-copy capabilities.
//!
//! Single source of truth for:
//! - platform hwaccel probe order (`hwaccel_candidates`)
//! - file zero-copy probe eligibility (`VideoDecoder::probe_native_file_frames`)
//! - native delivery selection (`crate::zero_copy::NativeDelivery`)
//! - machine-readable documentation (`docs/generated/decode_paths.json`)

use super::{DecodeBackend, ffmpeg};
use ffmpeg::ffi::AVHWDeviceType;
use ffmpeg::format::Pixel;

/// Host mode label reported when files decode to CPU-resident YUV420P.
pub const HOST_FILE_MODE_LABEL: &str = "Host YUV420P";
/// Host mode label reported when RTSP streams decode to CPU-resident YUV420P.
pub const HOST_RTSP_MODE_LABEL: &str = "RTSP host YUV420P";

/// Target operating system for a decode path entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    /// Linux (Vulkan zero-copy interop).
    Linux,
    /// Windows (DirectX 12 / D3D11VA zero-copy interop).
    Windows,
    /// macOS (Metal / VideoToolbox zero-copy interop).
    MacOs,
}

impl Platform {
    /// Target platform of the current build, if represented in the catalog.
    pub const fn current() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            Some(Self::Linux)
        }
        #[cfg(target_os = "windows")]
        {
            Some(Self::Windows)
        }
        #[cfg(target_os = "macos")]
        {
            Some(Self::MacOs)
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        {
            None
        }
    }

    /// Whether this entry applies to the current build target.
    pub const fn is_current(self) -> bool {
        matches!(
            (self, Self::current()),
            (Self::Linux, Some(Self::Linux))
                | (Self::Windows, Some(Self::Windows))
                | (Self::MacOs, Some(Self::MacOs))
        )
    }

    /// Canonical lowercase platform identifier for docs and diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Linux => "linux",
            Self::Windows => "windows",
            Self::MacOs => "macos",
        }
    }
}

/// Camera topology accepted for zero-copy native file delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraTopology {
    /// Hardware decode transfers frames to host memory; no GPU zero-copy delivery.
    None,
    /// 1 or 2 cameras with equal or mixed frame dimensions.
    SingleOrStereo,
    /// Exactly 2 cameras with equal or mixed frame dimensions.
    StereoOnly,
    /// Exactly 2 cameras with identical frame dimensions.
    EqualSizeStereo,
}

impl CameraTopology {
    /// Whether this topology enables zero-copy file delivery at all.
    pub const fn supports_zero_copy(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Whether a camera count alone could satisfy this topology (used before dimensions are known).
    pub const fn accepts_camera_count(self, count: usize) -> bool {
        match self {
            Self::None => false,
            Self::SingleOrStereo => matches!(count, 1 | 2),
            Self::StereoOnly | Self::EqualSizeStereo => count == 2,
        }
    }

    /// Whether the concrete camera extents satisfy this topology.
    pub fn accepts_sizes(self, sizes: &[(u32, u32)]) -> bool {
        match self {
            Self::None => false,
            Self::SingleOrStereo => matches!(sizes.len(), 1 | 2),
            Self::StereoOnly => sizes.len() == 2,
            Self::EqualSizeStereo => matches!(sizes, [left, right] if left == right),
        }
    }

    /// Human-readable topology description for `docs/generated/decode_paths.json`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "host-transfer",
            Self::SingleOrStereo => "1-2 cameras (equal or mixed)",
            Self::StereoOnly => "stereo (2 cameras)",
            Self::EqualSizeStereo => "equal-size stereo",
        }
    }
}

/// Declarative specification of one FFmpeg hardware decode path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodePathSpec {
    /// Stable unique slug for docs and diagnostics.
    pub id: &'static str,
    /// Operating system where this path is probed.
    pub platform: Platform,
    /// Reco decode backend enum variant.
    pub backend: DecodeBackend,
    /// FFmpeg hardware device type passed to `av_hwdevice_ctx_create`.
    pub hw_device_type: AVHWDeviceType,
    /// FFmpeg hardware pixel format emitted when zero-copy decode is active.
    pub hw_pix_fmt: Pixel,
    /// Probe priority within `platform` (1 = tried first).
    pub priority: u8,
    /// Camera topology eligible for zero-copy file delivery.
    pub zero_copy_files: CameraTopology,
    /// Whether RTSP supports retained zero-copy delivery (batch mode).
    pub zero_copy_rtsp: bool,
    /// Whether 10-bit (P010) zero-copy delivery is supported on this path.
    pub supports_10bit_zero_copy: bool,
    /// Whether wgpu plane texture features (`y_format | uv_format`) must be checked at selection.
    pub requires_plane_feature_check: bool,
    /// Whether multi-camera decoders must share one `SharedHwDevice` handle.
    pub requires_shared_hw_device: bool,
    /// Mode label reported by `FileSource::decode_mode()` when zero-copy is active.
    pub file_mode_label: Option<&'static str>,
    /// Mode label reported by `RtspSource::decode_mode()` when zero-copy is active.
    pub rtsp_mode_label: Option<&'static str>,
    /// Concise summary exported to `docs/generated/decode_paths.json`.
    pub summary: &'static str,
}

/// Canonical catalog of all FFmpeg hardware decode paths in Reco.
///
/// Entries are ordered by platform and ascending [`DecodePathSpec::priority`].
/// Every entry is compiled unconditionally so generated docs are byte-identical
/// across Linux, Windows, and macOS hosts.
pub const ALL_DECODE_PATHS: &[DecodePathSpec] = &[
    DecodePathSpec {
        id: "linux-cuda",
        platform: Platform::Linux,
        backend: DecodeBackend::Cuda,
        hw_device_type: AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA,
        hw_pix_fmt: Pixel::CUDA,
        priority: 1,
        zero_copy_files: CameraTopology::SingleOrStereo,
        zero_copy_rtsp: true,
        supports_10bit_zero_copy: true,
        requires_plane_feature_check: true,
        requires_shared_hw_device: false,
        file_mode_label: Some("GPU zero-copy (CUDA/Vulkan)"),
        rtsp_mode_label: Some("RTSP CUDA/Vulkan"),
        summary: "NVDEC via CUDA imported into Vulkan external-memory slot pools (CUDA device 0); batch-only for RTSP.",
    },
    DecodePathSpec {
        id: "linux-vaapi",
        platform: Platform::Linux,
        backend: DecodeBackend::Vaapi,
        hw_device_type: AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
        hw_pix_fmt: Pixel::VAAPI,
        priority: 2,
        zero_copy_files: CameraTopology::SingleOrStereo,
        zero_copy_rtsp: false,
        supports_10bit_zero_copy: true,
        requires_plane_feature_check: true,
        requires_shared_hw_device: false,
        file_mode_label: Some("VAAPI zero-copy (DRM/Vulkan)"),
        rtsp_mode_label: None,
        summary: "VA-API decode on Intel/AMD Linux exported via DRM_PRIME_2 and imported into Vulkan DMA-BUF textures for 1-2 camera files (NV12/P010); RTSP uses host transfer.",
    },
    DecodePathSpec {
        id: "windows-d3d11va",
        platform: Platform::Windows,
        backend: DecodeBackend::D3d11va,
        hw_device_type: AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA,
        hw_pix_fmt: Pixel::D3D11,
        priority: 1,
        zero_copy_files: CameraTopology::StereoOnly,
        zero_copy_rtsp: false,
        supports_10bit_zero_copy: true,
        requires_plane_feature_check: false,
        requires_shared_hw_device: true,
        file_mode_label: Some("D3D11VA zero-copy"),
        rtsp_mode_label: None,
        summary: "D3D11VA decode on a shared device imported into DX12 staging textures for stereo files; mono and RTSP fall back to host.",
    },
    DecodePathSpec {
        id: "windows-cuda",
        platform: Platform::Windows,
        backend: DecodeBackend::Cuda,
        hw_device_type: AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA,
        hw_pix_fmt: Pixel::CUDA,
        priority: 2,
        zero_copy_files: CameraTopology::None,
        zero_copy_rtsp: false,
        supports_10bit_zero_copy: false,
        requires_plane_feature_check: false,
        requires_shared_hw_device: false,
        file_mode_label: None,
        rtsp_mode_label: None,
        summary: "NVDEC fallback on Windows when D3D11VA is unavailable; transfers decoded frames to host YUV420P.",
    },
    DecodePathSpec {
        id: "macos-videotoolbox",
        platform: Platform::MacOs,
        backend: DecodeBackend::VideoToolbox,
        hw_device_type: AVHWDeviceType::AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
        hw_pix_fmt: Pixel::VIDEOTOOLBOX,
        priority: 1,
        zero_copy_files: CameraTopology::EqualSizeStereo,
        zero_copy_rtsp: false,
        supports_10bit_zero_copy: true,
        requires_plane_feature_check: true,
        requires_shared_hw_device: false,
        file_mode_label: Some("Metal zero-copy (VideoToolbox)"),
        rtsp_mode_label: None,
        summary: "VideoToolbox CVPixelBuffer/IOSurface zero-copy into Metal for equal-size stereo files; mono, mixed sizes, and RTSP fall back to host.",
    },
];

/// Hardware decode candidates for the current build target, in priority order.
pub fn current_platform_paths() -> impl Iterator<Item = &'static DecodePathSpec> {
    ALL_DECODE_PATHS
        .iter()
        .filter(|spec| spec.platform.is_current())
}

/// Look up the catalog entry for `backend` on the current build target.
pub fn decode_path_for_current_platform(backend: DecodeBackend) -> Option<&'static DecodePathSpec> {
    current_platform_paths().find(|spec| spec.backend == backend)
}

/// Look up the zero-copy file decode path for `backend` on the current build target.
pub fn file_zero_copy_path(backend: DecodeBackend) -> Option<&'static DecodePathSpec> {
    decode_path_for_current_platform(backend)
        .filter(|spec| spec.zero_copy_files.supports_zero_copy())
}

/// Look up the zero-copy RTSP decode path for `backend` on the current build target.
pub fn rtsp_zero_copy_path(backend: DecodeBackend) -> Option<&'static DecodePathSpec> {
    decode_path_for_current_platform(backend).filter(|spec| spec.zero_copy_rtsp)
}

/// Whether the current target supports zero-copy RTSP delivery for `camera_count` inputs.
pub fn rtsp_zero_copy_supported_for_count(camera_count: usize) -> bool {
    current_platform_paths()
        .any(|spec| spec.zero_copy_rtsp && spec.zero_copy_files.accepts_camera_count(camera_count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Serialize;
    use std::collections::HashSet;
    use std::path::PathBuf;

    #[derive(Serialize)]
    struct DecodePathsDoc {
        schema_version: u32,
        decode_paths: Vec<DecodePathEntry>,
    }

    #[derive(Serialize)]
    struct DecodePathEntry {
        id: &'static str,
        platform: &'static str,
        backend: String,
        priority: u8,
        zero_copy_files: &'static str,
        zero_copy_rtsp: &'static str,
        ten_bit_zero_copy: bool,
        shared_hw_device: bool,
        file_mode_label: Option<&'static str>,
        rtsp_mode_label: Option<&'static str>,
        summary: &'static str,
    }

    fn docs_json_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("docs/generated/decode_paths.json")
    }

    #[test]
    fn catalog_invariants_hold() {
        let mut ids = HashSet::new();
        let mut platform_backends = HashSet::new();
        for platform in [Platform::Linux, Platform::Windows, Platform::MacOs] {
            let mut prev_priority = 0u8;
            let entries: Vec<_> = ALL_DECODE_PATHS
                .iter()
                .filter(|spec| spec.platform == platform)
                .collect();
            assert!(!entries.is_empty(), "missing entries for {platform:?}");
            for spec in entries {
                assert!(ids.insert(spec.id), "duplicate decode path id: {}", spec.id);
                assert!(
                    platform_backends.insert((spec.platform.label(), spec.backend.label())),
                    "duplicate (platform, backend): {:?}",
                    spec.id
                );
                assert!(
                    spec.priority > prev_priority,
                    "priorities must be strictly ascending for {platform:?}: {}",
                    spec.id
                );
                prev_priority = spec.priority;
                assert_eq!(
                    spec.zero_copy_files.supports_zero_copy(),
                    spec.file_mode_label.is_some(),
                    "file_mode_label mismatch for {}",
                    spec.id
                );
                assert_eq!(
                    spec.zero_copy_rtsp,
                    spec.rtsp_mode_label.is_some(),
                    "rtsp_mode_label mismatch for {}",
                    spec.id
                );
                if spec.zero_copy_rtsp {
                    assert!(
                        spec.zero_copy_files.supports_zero_copy(),
                        "RTSP zero-copy path must also specify camera topology: {}",
                        spec.id
                    );
                }
            }
        }
    }

    #[test]
    fn camera_topology_acceptance_matches_contract() {
        assert!(!CameraTopology::None.accepts_sizes(&[(1920, 1080)]));
        assert!(!CameraTopology::None.accepts_sizes(&[(1920, 1080), (1920, 1080)]));

        assert!(!CameraTopology::SingleOrStereo.accepts_sizes(&[]));
        assert!(CameraTopology::SingleOrStereo.accepts_sizes(&[(1920, 1080)]));
        assert!(CameraTopology::SingleOrStereo.accepts_sizes(&[(1920, 1080), (1280, 720)]));
        assert!(!CameraTopology::SingleOrStereo.accepts_sizes(&[(1920, 1080); 3]));

        assert!(!CameraTopology::StereoOnly.accepts_sizes(&[(1920, 1080)]));
        assert!(CameraTopology::StereoOnly.accepts_sizes(&[(1920, 1080), (1280, 720)]));
        assert!(!CameraTopology::StereoOnly.accepts_sizes(&[(1920, 1080); 3]));

        assert!(!CameraTopology::EqualSizeStereo.accepts_sizes(&[(1920, 1080)]));
        assert!(CameraTopology::EqualSizeStereo.accepts_sizes(&[(1920, 1080), (1920, 1080)]));
        assert!(!CameraTopology::EqualSizeStereo.accepts_sizes(&[(1920, 1080), (1280, 720)]));
    }

    #[test]
    fn current_platform_hwaccel_order_matches_policy() {
        let backends: Vec<_> = current_platform_paths().map(|s| s.backend).collect();
        #[cfg(target_os = "linux")]
        assert_eq!(backends, vec![DecodeBackend::Cuda, DecodeBackend::Vaapi]);
        #[cfg(target_os = "windows")]
        assert_eq!(backends, vec![DecodeBackend::D3d11va, DecodeBackend::Cuda]);
        #[cfg(target_os = "macos")]
        assert_eq!(backends, vec![DecodeBackend::VideoToolbox]);
    }

    #[test]
    fn exported_decode_paths_catalog_matches_docs_json() {
        let doc = DecodePathsDoc {
            schema_version: 1,
            decode_paths: ALL_DECODE_PATHS
                .iter()
                .map(|spec| DecodePathEntry {
                    id: spec.id,
                    platform: spec.platform.label(),
                    backend: spec.backend.label().to_string(),
                    priority: spec.priority,
                    zero_copy_files: spec.zero_copy_files.label(),
                    zero_copy_rtsp: if spec.zero_copy_rtsp {
                        "batch-only"
                    } else {
                        "host-fallback"
                    },
                    ten_bit_zero_copy: spec.supports_10bit_zero_copy,
                    shared_hw_device: spec.requires_shared_hw_device,
                    file_mode_label: spec.file_mode_label,
                    rtsp_mode_label: spec.rtsp_mode_label,
                    summary: spec.summary,
                })
                .collect(),
        };
        let mut actual =
            serde_json::to_string_pretty(&doc).expect("serialize decode paths catalog");
        actual.push('\n');

        let path = docs_json_path();
        if std::env::var_os("RECO_UPDATE_DOCS").is_some() {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("create docs/generated");
            }
            std::fs::write(&path, &actual).expect("write docs/generated/decode_paths.json");
            return;
        }

        let expected = std::fs::read_to_string(&path).unwrap_or_else(|err| {
            panic!(
                "missing {} ({err}); run `RECO_UPDATE_DOCS=1 cargo test -p reco-io exported_decode_paths_catalog_matches_docs_json`",
                path.display()
            )
        });
        assert_eq!(
            actual,
            expected,
            "{} is out of date; run `RECO_UPDATE_DOCS=1 cargo test -p reco-io exported_decode_paths_catalog_matches_docs_json`",
            path.display()
        );
    }
}
