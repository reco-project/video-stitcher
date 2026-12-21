//! Declarative catalog of FFmpeg hardware decode paths and zero-copy capabilities.
//!
//! Single source of truth for platform hwaccel probe order, zero-copy file/RTSP
//! delivery selection, and `docs/generated/decode_paths.json`.

use super::{DecodeBackend, ffmpeg};
use ffmpeg::ffi::AVHWDeviceType;
use ffmpeg::format::Pixel;

/// Host mode label reported when files decode to CPU-resident YUV420P.
pub const HOST_FILE_MODE_LABEL: &str = "Host YUV420P";
/// Host mode label reported when files decode to CPU-resident NV12.
pub const HOST_FILE_NV12_MODE_LABEL: &str = "Host NV12";
/// Host mode label reported when files decode to CPU-resident 10-bit P010.
pub const HOST_FILE_P010_MODE_LABEL: &str = "Host P010";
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

    /// Whether a camera count alone could satisfy this topology.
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
/// Ordered by platform and ascending [`DecodePathSpec::priority`], compiled
/// unconditionally so generated docs are byte-identical across targets.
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

/// Per-backend hardware decoder resource sizing and sharing policy.
///
/// Centralizes thread counts, extra hardware surface reserves, multi-camera
/// device sharing, and conservative GPU working-set estimation for lookahead
/// admission so policy is never duplicated across decoder and session modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodeResourcePolicy {
    /// FFmpeg `AVCodecContext::thread_count` (`0` = automatic for software decode,
    /// `1` for hardware decoders to prevent frame-threading surface-pool inflation).
    pub thread_count: usize,
    /// Extra hardware surfaces requested via `AVCodecContext::extra_hw_frames`.
    pub extra_hw_frames: i32,
    /// Whether multi-camera file workers should share one `AVHWDeviceContext`.
    pub share_hw_device: bool,
    /// Conservative active surface count per camera (DPB + output + staging)
    /// used to reserve decoder headroom before sizing lookahead pools.
    pub estimated_surfaces_per_camera: usize,
    /// Fixed per-decoder driver/context memory in bytes (excluding surfaces).
    pub estimated_fixed_bytes_per_camera: usize,
    /// Row-height alignment in pixels applied by the backend surface allocator.
    pub height_alignment: u32,
}

impl DecodeResourcePolicy {
    /// Return the resource policy for `backend`.
    pub(crate) const fn for_backend(backend: DecodeBackend) -> Self {
        match backend {
            DecodeBackend::Cuda => Self {
                thread_count: 1,
                extra_hw_frames: 0,
                share_hw_device: true,
                estimated_surfaces_per_camera: 15,
                estimated_fixed_bytes_per_camera: 160 * 1024 * 1024,
                height_alignment: 64,
            },
            DecodeBackend::D3d11va => Self {
                thread_count: 1,
                extra_hw_frames: 8,
                share_hw_device: true,
                estimated_surfaces_per_camera: 28,
                estimated_fixed_bytes_per_camera: 32 * 1024 * 1024,
                height_alignment: 128,
            },
            DecodeBackend::Vaapi => Self {
                thread_count: 1,
                extra_hw_frames: 8,
                share_hw_device: false,
                estimated_surfaces_per_camera: 22,
                estimated_fixed_bytes_per_camera: 32 * 1024 * 1024,
                height_alignment: 64,
            },
            DecodeBackend::VideoToolbox => Self {
                thread_count: 1,
                extra_hw_frames: 0,
                share_hw_device: false,
                estimated_surfaces_per_camera: 10,
                estimated_fixed_bytes_per_camera: 64 * 1024 * 1024,
                height_alignment: 16,
            },
            DecodeBackend::Software => Self {
                thread_count: 0,
                extra_hw_frames: 0,
                share_hw_device: false,
                estimated_surfaces_per_camera: 0,
                estimated_fixed_bytes_per_camera: 0,
                height_alignment: 2,
            },
        }
    }

    /// Extra hardware surfaces requested for synchronous packet-ring decoders,
    /// which hold at most one live exported frame per cursor (plus one margin)
    /// without a buffered `decode_stream` queue.
    pub(crate) const fn packet_ring_extra_hw_frames(self) -> i32 {
        if self.extra_hw_frames > 2 {
            2
        } else {
            self.extra_hw_frames
        }
    }

    /// Surface count saved per decoder in packet-ring mode relative to buffered streaming.
    pub(crate) const fn packet_ring_surface_savings(self) -> usize {
        let diff = self.extra_hw_frames - self.packet_ring_extra_hw_frames();
        if diff > 0 { diff as usize } else { 0 }
    }

    /// Worst-case active surface count per camera across unprobed later segments
    /// of a chained recording (e.g. a later segment switching to max-ref16 H.264/HEVC).
    #[cfg(feature = "gpu")]
    pub(crate) const fn max_chained_surfaces_per_camera(self, backend: DecodeBackend) -> usize {
        let min_ref16 = match backend {
            DecodeBackend::Cuda => 21,
            DecodeBackend::D3d11va => 28,
            DecodeBackend::Vaapi => 22,
            DecodeBackend::VideoToolbox => 16,
            DecodeBackend::Software => 0,
        };
        if self.estimated_surfaces_per_camera > min_ref16 {
            self.estimated_surfaces_per_camera
        } else {
            min_ref16
        }
    }

    /// Estimate GPU/unified working-set memory (bytes) required by one camera
    /// decoder for `size`, `is_10bit`, and an explicit `surfaces` count.
    pub(crate) fn estimate_camera_working_set_bytes_for_surfaces(
        self,
        size: (u32, u32),
        is_10bit: bool,
        surfaces: usize,
    ) -> usize {
        if surfaces == 0 && self.estimated_fixed_bytes_per_camera == 0 {
            return 0;
        }
        let align = u64::from(self.height_alignment.max(2));
        let (w, h) = size;
        let bps = if is_10bit { 2u64 } else { 1u64 };
        let aligned_h = u64::from(h).div_ceil(align).saturating_mul(align);
        let surface_bytes = u64::from(w).saturating_mul(aligned_h).saturating_mul(3) / 2;
        let surface_bytes = surface_bytes.saturating_mul(bps);
        let cam_bytes = surface_bytes
            .saturating_mul(surfaces as u64)
            .saturating_add(self.estimated_fixed_bytes_per_camera as u64);
        usize::try_from(cam_bytes).unwrap_or(usize::MAX)
    }

    /// Estimate GPU/unified working-set memory (bytes) required by concurrent
    /// camera decoders for `sizes` and `is_10bit` flags.
    #[cfg(test)]
    pub(crate) fn estimate_gpu_working_set_bytes(
        self,
        sizes: &[(u32, u32)],
        is_10bit: &[bool],
    ) -> usize {
        let mut total = 0usize;
        for (idx, &size) in sizes.iter().enumerate() {
            let ten_bit = is_10bit.get(idx).copied().unwrap_or(false);
            total = total.saturating_add(self.estimate_camera_working_set_bytes_for_surfaces(
                size,
                ten_bit,
                self.estimated_surfaces_per_camera,
            ));
        }
        total
    }
}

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

    #[test]
    fn catalog_invariants_and_topology_contract() {
        let mut ids = HashSet::new();
        let mut pairs = HashSet::new();
        for platform in [Platform::Linux, Platform::Windows, Platform::MacOs] {
            let mut prev = 0u8;
            let entries: Vec<_> = ALL_DECODE_PATHS
                .iter()
                .filter(|s| s.platform == platform)
                .collect();
            assert!(!entries.is_empty());
            for s in entries {
                assert!(ids.insert(s.id));
                assert!(pairs.insert((s.platform.label(), s.backend.label())));
                assert!(s.priority > prev);
                prev = s.priority;
                assert_eq!(
                    s.zero_copy_files.supports_zero_copy(),
                    s.file_mode_label.is_some()
                );
                assert_eq!(s.zero_copy_rtsp, s.rtsp_mode_label.is_some());
                if s.zero_copy_rtsp {
                    assert!(s.zero_copy_files.supports_zero_copy());
                }
            }
        }
        let hd = (1920, 1080);
        let sd = (1280, 720);
        for (topo, sizes, ok) in [
            (CameraTopology::None, &[hd][..], false),
            (CameraTopology::SingleOrStereo, &[][..], false),
            (CameraTopology::SingleOrStereo, &[hd][..], true),
            (CameraTopology::SingleOrStereo, &[hd, sd][..], true),
            (CameraTopology::SingleOrStereo, &[hd, hd, hd][..], false),
            (CameraTopology::StereoOnly, &[hd][..], false),
            (CameraTopology::StereoOnly, &[hd, sd][..], true),
            (CameraTopology::EqualSizeStereo, &[hd, hd][..], true),
            (CameraTopology::EqualSizeStereo, &[hd, sd][..], false),
        ] {
            assert_eq!(topo.accepts_sizes(sizes), ok, "{topo:?} {sizes:?}");
        }
        let backends: Vec<_> = current_platform_paths().map(|s| s.backend).collect();
        #[cfg(target_os = "linux")]
        assert_eq!(backends, vec![DecodeBackend::Cuda, DecodeBackend::Vaapi]);
        #[cfg(target_os = "windows")]
        assert_eq!(backends, vec![DecodeBackend::D3d11va, DecodeBackend::Cuda]);
        #[cfg(target_os = "macos")]
        assert_eq!(backends, vec![DecodeBackend::VideoToolbox]);
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        assert!(backends.is_empty());

        for hw in [
            DecodeBackend::Cuda,
            DecodeBackend::D3d11va,
            DecodeBackend::Vaapi,
            DecodeBackend::VideoToolbox,
        ] {
            let p = DecodeResourcePolicy::for_backend(hw);
            assert_eq!(p.thread_count, 1, "{hw:?} must default to 1 thread");
            assert!(p.estimated_surfaces_per_camera > 0);
        }
        assert_eq!(
            DecodeResourcePolicy::for_backend(DecodeBackend::Software).thread_count,
            0
        );
        assert_eq!(
            DecodeResourcePolicy::for_backend(DecodeBackend::Software)
                .estimate_gpu_working_set_bytes(&[(7680, 4320); 2], &[true, true]),
            0
        );
        let cuda_8k_stereo = DecodeResourcePolicy::for_backend(DecodeBackend::Cuda)
            .estimate_gpu_working_set_bytes(&[(7680, 4320); 2], &[true, true]);
        assert!(
            (3_000_000_000..=3_600_000_000).contains(&cuda_8k_stereo),
            "unexpected CUDA 8K10 stereo working set: {cuda_8k_stereo}"
        );
        let d3d_8k_stereo = DecodeResourcePolicy::for_backend(DecodeBackend::D3d11va)
            .estimate_gpu_working_set_bytes(&[(7680, 4320); 2], &[true, true]);
        assert!(
            (5_200_000_000..=6_000_000_000).contains(&d3d_8k_stereo),
            "unexpected D3D11VA 8K10 stereo working set: {d3d_8k_stereo}"
        );
        let d3d_policy = DecodeResourcePolicy::for_backend(DecodeBackend::D3d11va);
        assert_eq!(d3d_policy.packet_ring_extra_hw_frames(), 2);
        assert_eq!(d3d_policy.packet_ring_surface_savings(), 6);
        let vaapi_policy = DecodeResourcePolicy::for_backend(DecodeBackend::Vaapi);
        assert_eq!(vaapi_policy.packet_ring_extra_hw_frames(), 2);
        assert_eq!(vaapi_policy.packet_ring_surface_savings(), 6);
        assert_eq!(
            DecodeResourcePolicy::for_backend(DecodeBackend::Cuda).packet_ring_surface_savings(),
            0
        );
    }

    #[test]
    fn exported_decode_paths_catalog_matches_docs_json() {
        let doc = DecodePathsDoc {
            schema_version: 1,
            decode_paths: ALL_DECODE_PATHS
                .iter()
                .map(|s| DecodePathEntry {
                    id: s.id,
                    platform: s.platform.label(),
                    backend: s.backend.label().to_string(),
                    priority: s.priority,
                    zero_copy_files: s.zero_copy_files.label(),
                    zero_copy_rtsp: if s.zero_copy_rtsp {
                        "batch-only"
                    } else {
                        "host-fallback"
                    },
                    ten_bit_zero_copy: s.supports_10bit_zero_copy,
                    shared_hw_device: s.requires_shared_hw_device,
                    file_mode_label: s.file_mode_label,
                    rtsp_mode_label: s.rtsp_mode_label,
                    summary: s.summary,
                })
                .collect(),
        };
        let mut actual = serde_json::to_string_pretty(&doc).expect("serialize decode paths");
        actual.push('\n');

        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/generated/decode_paths.json");
        if std::env::var_os("RECO_UPDATE_DOCS").is_some() {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("create docs/generated");
            }
            std::fs::write(&path, &actual).expect("write decode_paths.json");
            return;
        }
        let expected = std::fs::read_to_string(&path).unwrap_or_else(|err| {
            panic!("missing {} ({err}); run `RECO_UPDATE_DOCS=1 cargo test -p reco-io exported_decode_paths_catalog_matches_docs_json`", path.display())
        });
        assert_eq!(
            actual,
            expected,
            "{} is out of date; run `RECO_UPDATE_DOCS=1 cargo test -p reco-io exported_decode_paths_catalog_matches_docs_json`",
            path.display()
        );
    }
}
