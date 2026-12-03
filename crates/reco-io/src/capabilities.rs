//! Declarative runtime I/O capability summary for `reco-io`.
//!
//! Combines the static encoder, container, and hardware decode catalogs with
//! live FFmpeg registration probes and compiled capture backends into one
//! structured, serializable report consumed by `reco info [--json]` and
//! `reco-gui`.

use serde::Serialize;

use crate::output::Codec;

/// One video encoder registered in the active FFmpeg runtime.
#[derive(Debug, Clone, Serialize)]
pub struct EncoderCapability {
    /// FFmpeg codec name (e.g. `"h264_nvenc"`, `"libx264"`).
    pub name: &'static str,
    /// Output video codec (`"H.264"`, `"HEVC"`, `"AV1"`).
    pub codec: &'static str,
    /// Hardware or software backend family (`"NVENC"`, `"VAAPI"`, `"Software"`, ...).
    pub family: &'static str,
    /// Whether this encoder is hardware-accelerated.
    pub hardware: bool,
    /// Whether this encoder supports 10-bit HEVC Main 10 output.
    pub main10: bool,
    /// Maximum supported output width in pixels.
    pub max_width: u32,
    /// Maximum supported output height in pixels.
    pub max_height: u32,
    /// Human-readable description reported by FFmpeg.
    pub description: String,
}

/// One output container supported by Reco's muxer policy.
#[derive(Debug, Clone, Serialize)]
pub struct ContainerCapability {
    /// Display name (`"MP4"`, `"MP4 (Fragmented)"`, `"MOV"`, `"MKV"`, `"FLV"`).
    pub name: &'static str,
    /// FFmpeg muxer short name (`"mp4"`, `"mov"`, `"matroska"`, `"flv"`).
    pub muxer: &'static str,
    /// Supported video codecs summary.
    pub codecs: &'static str,
    /// Whether HDR10 / 10-bit colour signalling is supported.
    pub hdr10: bool,
    /// Whether output is fragmented for live/crash-resilient writing.
    pub fragmented: bool,
    /// Explicit HEVC sample-entry codec tag when required (`"hvc1"` on MP4/MOV).
    pub hevc_tag: Option<&'static str>,
}

/// One platform hardware decode path from the declarative decode catalog.
#[derive(Debug, Clone, Serialize)]
pub struct DecodePathCapability {
    /// Stable catalog identifier (e.g. `"linux-cuda"`, `"linux-vaapi"`).
    pub id: &'static str,
    /// Human-readable backend name (`"NVDEC (CUDA)"`, `"VA-API"`, ...).
    pub backend: &'static str,
    /// Selection priority on this platform (lower is tried first).
    pub priority: u8,
    /// Zero-copy topology support for file inputs.
    pub zero_copy_files: &'static str,
    /// Zero-copy support for RTSP streams (`"batch-only"` or `"host-fallback"`).
    pub zero_copy_rtsp: &'static str,
    /// Whether 10-bit P010 zero-copy is supported on this path.
    pub ten_bit_zero_copy: bool,
    /// Whether the active GPU satisfies this path's zero-copy interop
    /// requirements (`None` when probed without a GPU context).
    pub gpu_zero_copy_ready: Option<bool>,
    /// Concise contract summary.
    pub summary: &'static str,
}

/// Complete I/O capability snapshot for the current build and host.
#[derive(Debug, Clone, Serialize)]
pub struct IoCapabilities {
    /// Compiled I/O feature backends (`"ffmpeg"`, `"gstreamer"`, `"libcamera"`, `"v4l2"`, `"rpi"`).
    pub backends: Vec<&'static str>,
    /// Video codecs with at least one registered encoder (`"h264"`, `"hevc"`, `"av1"`).
    pub available_codecs: Vec<&'static str>,
    /// Registered encoders across all codecs, in catalog preference order.
    pub encoders: Vec<EncoderCapability>,
    /// Supported output containers and muxer policies.
    pub containers: Vec<ContainerCapability>,
    /// Hardware decode paths applicable to the current operating system.
    pub decode_paths: Vec<DecodePathCapability>,
}

impl IoCapabilities {
    /// Whether at least one encoder is registered for `codec`.
    pub fn has_codec(&self, codec: Codec) -> bool {
        let key = codec_key(codec);
        self.available_codecs.contains(&key)
    }

    /// Iterate over registered encoders for a single [`Codec`].
    pub fn encoders_for(&self, codec: Codec) -> impl Iterator<Item = &EncoderCapability> {
        let label = codec_label(codec);
        self.encoders.iter().filter(move |enc| enc.codec == label)
    }
}

const fn codec_key(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => "h264",
        Codec::HEVC => "hevc",
        Codec::AV1 => "av1",
    }
}

const fn codec_label(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => "H.264",
        Codec::HEVC => "HEVC",
        Codec::AV1 => "AV1",
    }
}

fn compiled_io_backends() -> Vec<&'static str> {
    let mut backends = Vec::new();
    if cfg!(feature = "ffmpeg") {
        backends.push("ffmpeg");
    }
    if cfg!(feature = "gstreamer") {
        backends.push("gstreamer");
    }
    if cfg!(feature = "libcamera") {
        backends.push("libcamera");
    }
    if cfg!(feature = "v4l2") {
        backends.push("v4l2");
    }
    if cfg!(feature = "rpi") {
        backends.push("rpi");
    }
    backends
}

/// Probe compiled I/O backends, registered FFmpeg encoders, container policies,
/// and current-platform hardware decode paths without requiring a GPU context.
pub fn probe() -> IoCapabilities {
    probe_inner(|_| None)
}

/// Probe I/O capabilities and evaluate per-path zero-copy readiness against the
/// active Vulkan/DX12/Metal GPU context.
#[cfg(feature = "gpu")]
pub fn probe_with_gpu(gpu: &reco_core::gpu::GpuContext) -> IoCapabilities {
    probe_inner(|id| Some(gpu_ready_for_decode_path(id, gpu)))
}

#[cfg(feature = "gpu")]
fn gpu_ready_for_decode_path(id: &str, gpu: &reco_core::gpu::GpuContext) -> bool {
    match id {
        "linux-cuda" => gpu.supports_cuda_zero_copy(),
        "linux-vaapi" => gpu.supports_dmabuf_zero_copy(),
        "windows-d3d11va" => gpu.is_dx12(),
        "macos-videotoolbox" => gpu.is_metal(),
        _ => false,
    }
}

fn probe_inner(gpu_ready: impl Fn(&str) -> Option<bool>) -> IoCapabilities {
    let backends = compiled_io_backends();

    #[cfg(feature = "ffmpeg")]
    let (encoders, available_codecs, containers, decode_paths) = {
        use crate::ffmpeg::decoder::catalog::current_platform_paths;
        use crate::ffmpeg::encoder::catalog::ALL_ENCODERS;
        use crate::ffmpeg::encoder::container::{ALL_CONTAINERS, ContainerPolicy};
        use crate::output::BitDepth;

        crate::init();

        let encoders: Vec<EncoderCapability> = ALL_ENCODERS
            .iter()
            .filter_map(|spec| {
                ffmpeg_next::encoder::find_by_name(spec.name).map(|found| EncoderCapability {
                    name: spec.name,
                    codec: spec.codec.label(),
                    family: spec.family.label(),
                    hardware: spec.is_hardware(),
                    main10: spec.staging_for(BitDepth::Ten).is_some(),
                    max_width: spec.max_width,
                    max_height: spec.max_height,
                    description: found.description().to_string(),
                })
            })
            .collect();

        let available_codecs: Vec<&'static str> = [Codec::H264, Codec::HEVC, Codec::AV1]
            .into_iter()
            .filter(|&codec| {
                let label = codec_label(codec);
                encoders.iter().any(|enc| enc.codec == label)
            })
            .map(codec_key)
            .collect();

        let containers: Vec<ContainerCapability> = ALL_CONTAINERS
            .iter()
            .map(|spec| {
                let policy = ContainerPolicy::for_container(spec.container);
                let hevc_tag = policy
                    .codec_tag(ffmpeg_next::codec::Id::HEVC, true)
                    .map(|_| "hvc1");
                ContainerCapability {
                    name: spec.name,
                    muxer: policy.muxer_name(),
                    codecs: spec.codecs,
                    hdr10: spec.hdr10,
                    fragmented: policy.is_fragmented(),
                    hevc_tag,
                }
            })
            .collect();

        let decode_paths: Vec<DecodePathCapability> = current_platform_paths()
            .map(|spec| DecodePathCapability {
                id: spec.id,
                backend: spec.backend.label(),
                priority: spec.priority,
                zero_copy_files: spec.zero_copy_files.label(),
                zero_copy_rtsp: if spec.zero_copy_rtsp {
                    "batch-only"
                } else {
                    "host-fallback"
                },
                ten_bit_zero_copy: spec.supports_10bit_zero_copy,
                gpu_zero_copy_ready: gpu_ready(spec.id),
                summary: spec.summary,
            })
            .collect();

        (encoders, available_codecs, containers, decode_paths)
    };

    #[cfg(not(feature = "ffmpeg"))]
    let (encoders, available_codecs, containers, decode_paths) = {
        let _ = gpu_ready;
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    IoCapabilities {
        backends,
        available_codecs,
        encoders,
        containers,
        decode_paths,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_reports_compiled_backends_and_serializes() {
        let caps = probe();
        let json = serde_json::to_string(&caps).expect("serialize IoCapabilities");
        assert!(json.contains("\"backends\""));
        assert!(json.contains("\"encoders\""));
        assert!(json.contains("\"containers\""));
        assert!(json.contains("\"decode_paths\""));

        #[cfg(feature = "ffmpeg")]
        {
            assert!(caps.backends.contains(&"ffmpeg"));
            assert_eq!(caps.containers.len(), 5);
            assert!(
                caps.decode_paths
                    .iter()
                    .all(|path| path.gpu_zero_copy_ready.is_none())
            );
            for codec in [Codec::H264, Codec::HEVC, Codec::AV1] {
                assert_eq!(
                    caps.has_codec(codec),
                    caps.encoders_for(codec).next().is_some()
                );
            }
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            assert!(!caps.backends.contains(&"ffmpeg"));
            assert!(caps.encoders.is_empty());
            assert!(caps.containers.is_empty());
            assert!(caps.decode_paths.is_empty());
        }
    }
}
