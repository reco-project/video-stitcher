//! `reco info [--json]` — structured system, GPU, I/O, and AI capability report.

use std::fmt::Write as _;

use reco_core::gpu::GpuContext;
use reco_io::capabilities::IoCapabilities;
use reco_io::output::Codec;
use serde::Serialize;

/// GPU adapter and zero-copy interop capabilities.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct GpuInfo {
    pub(crate) name: String,
    pub(crate) backend: String,
    pub(crate) driver: String,
    pub(crate) max_texture_dimension_2d: u32,
    pub(crate) unified_memory: bool,
    pub(crate) supports_10bit: bool,
    pub(crate) supports_cuda_zero_copy: bool,
    pub(crate) supports_dmabuf_zero_copy: bool,
    pub(crate) supports_zero_copy: bool,
}

impl GpuInfo {
    fn from_context(gpu: &GpuContext) -> Self {
        let features = gpu.device().features();
        Self {
            name: gpu.gpu_name().to_string(),
            backend: gpu.backend_name().to_string(),
            driver: gpu.driver_info().to_string(),
            max_texture_dimension_2d: gpu.max_texture_dimension_2d(),
            unified_memory: gpu.has_unified_memory(),
            supports_10bit: features.contains(reco_core::wgpu::Features::TEXTURE_FORMAT_16BIT_NORM),
            supports_cuda_zero_copy: gpu.supports_cuda_zero_copy(),
            supports_dmabuf_zero_copy: gpu.supports_dmabuf_zero_copy(),
            supports_zero_copy: gpu.supports_zero_copy(),
        }
    }
}

/// Complete capability report emitted by `reco info [--json]`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct SystemInfo {
    pub(crate) schema_version: u32,
    pub(crate) version: &'static str,
    pub(crate) platform: &'static str,
    pub(crate) arch: &'static str,
    pub(crate) gpu: Option<GpuInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_error: Option<String>,
    pub(crate) io: IoCapabilities,
    #[cfg(feature = "detectors")]
    pub(crate) detectors: Option<reco_autocam::DetectorCapabilities>,
    #[cfg(not(feature = "detectors"))]
    pub(crate) detectors: Option<serde_json::Value>,
}

/// Probe GPU, I/O, and detection capabilities without aborting on headless hosts.
pub(crate) fn collect_info() -> SystemInfo {
    let (gpu_info, gpu_error, io) = match GpuContext::new_blocking() {
        Ok(gpu) => {
            let info = GpuInfo::from_context(&gpu);
            let io = reco_io::capabilities::probe_with_gpu(&gpu);
            (Some(info), None, io)
        }
        Err(err) => (None, Some(err.to_string()), reco_io::capabilities::probe()),
    };

    #[cfg(feature = "detectors")]
    let detectors = Some(reco_autocam::probe_capabilities());
    #[cfg(not(feature = "detectors"))]
    let detectors = None;

    SystemInfo {
        schema_version: 1,
        version: env!("CARGO_PKG_VERSION"),
        platform: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        gpu: gpu_info,
        gpu_error,
        io,
        detectors,
    }
}

/// Format [`SystemInfo`] as human-readable terminal text.
pub(crate) fn format_human(info: &SystemInfo) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Reco {} ({}/{})",
        info.version, info.platform, info.arch
    );

    if let Some(gpu) = &info.gpu {
        let _ = writeln!(out, "GPU: {}", gpu.name);
        let _ = writeln!(out, "Backend: {}", gpu.backend);
        let _ = writeln!(out, "Driver: {}", gpu.driver);
        let _ = writeln!(
            out,
            "Features: max_tex={}px, 10-bit={}, zero_copy={} (cuda={}, dmabuf={})",
            gpu.max_texture_dimension_2d,
            yes_no(gpu.supports_10bit),
            yes_no(gpu.supports_zero_copy),
            yes_no(gpu.supports_cuda_zero_copy),
            yes_no(gpu.supports_dmabuf_zero_copy),
        );
    } else if let Some(err) = &info.gpu_error {
        let _ = writeln!(out, "GPU: unavailable ({err})");
    } else {
        let _ = writeln!(out, "GPU: unavailable");
    }

    let _ = writeln!(out, "\nI/O backends: {}", info.io.backends.join(", "));

    let _ = writeln!(out, "\nHardware decode paths:");
    if info.io.decode_paths.is_empty() {
        let _ = writeln!(out, "  (none for this platform)");
    } else {
        for path in &info.io.decode_paths {
            let gpu_ready = match path.gpu_zero_copy_ready {
                Some(true) => "ready",
                Some(false) => "unavailable on GPU",
                None => "unprobed",
            };
            let ten_bit = if path.ten_bit_zero_copy {
                "10-bit"
            } else {
                "8-bit"
            };
            let _ = writeln!(
                out,
                "  {} [{}] — files: {}, rtsp: {}, {} (GPU: {})",
                path.id,
                path.backend,
                path.zero_copy_files,
                path.zero_copy_rtsp,
                ten_bit,
                gpu_ready
            );
        }
    }

    let _ = writeln!(out, "\nVideo encoders:");
    if info.io.encoders.is_empty() {
        let _ = writeln!(out, "  (none found)");
    } else {
        for (label, codec) in [
            ("H.264", Codec::H264),
            ("HEVC", Codec::HEVC),
            ("AV1", Codec::AV1),
        ] {
            let mut encs = info.io.encoders_for(codec).peekable();
            if encs.peek().is_none() {
                continue;
            }
            let _ = writeln!(out, "  {label}:");
            for enc in encs {
                let tag = if enc.hardware { "HW" } else { "SW" };
                let bit = if enc.main10 { ", Main10" } else { "" };
                let _ = writeln!(
                    out,
                    "    {} [{} / {}{}] — {}",
                    enc.name, tag, enc.family, bit, enc.description
                );
            }
        }
    }

    let _ = writeln!(out, "\nContainers:");
    for container in &info.io.containers {
        let hdr = if container.hdr10 { "HDR10" } else { "8-bit" };
        let _ = writeln!(
            out,
            "  {} ({}) — {} [{}]",
            container.name, container.muxer, container.codecs, hdr
        );
    }

    let _ = writeln!(out, "\nAI detection:");
    #[cfg(feature = "detectors")]
    if let Some(det) = &info.detectors {
        if det.compiled_backends.is_empty() {
            let _ = writeln!(out, "  (no detector backends compiled)");
        } else {
            let names: Vec<&str> = det.compiled_backends.iter().map(|b| b.name).collect();
            let _ = writeln!(out, "  Compiled backends: {}", names.join(", "));
        }
        if let Some(ort) = &det.ort_probe {
            if ort.is_available() {
                let _ = writeln!(out, "  ONNX Runtime EPs: {}", ort.providers.join(", "));
            } else {
                let _ = writeln!(out, "  ONNX Runtime: unavailable");
            }
            for err in &ort.errors {
                let _ = writeln!(out, "  Provider note: {err}");
            }
        }
    }
    #[cfg(not(feature = "detectors"))]
    {
        let _ = writeln!(out, "  (disabled — built without detectors feature)");
    }

    out
}

const fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

/// Run `reco info [--json]`.
pub(crate) fn run_info(json: bool) -> anyhow::Result<()> {
    let info = collect_info();
    if json {
        println!("{}", serde_json::to_string_pretty(&info)?);
    } else {
        print!("{}", format_human(&info));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_info_serializes_without_gpu() {
        let info = SystemInfo {
            schema_version: 1,
            version: env!("CARGO_PKG_VERSION"),
            platform: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            gpu: None,
            gpu_error: Some("headless test host".into()),
            io: reco_io::capabilities::probe(),
            detectors: None,
        };

        let json_str = serde_json::to_string_pretty(&info).expect("serialize SystemInfo");
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("SystemInfo JSON must parse");
        assert_eq!(parsed["schema_version"], 1);
        assert!(parsed["gpu"].is_null());
        assert_eq!(parsed["gpu_error"], "headless test host");
        assert!(parsed["io"]["backends"].is_array());
        assert!(parsed["io"]["encoders"].is_array());
        assert!(parsed["io"]["containers"].is_array());
        assert!(parsed["io"]["decode_paths"].is_array());

        let human = format_human(&info);
        assert!(human.contains("GPU: unavailable (headless test host)"));
        assert!(human.contains("Hardware decode paths:"));
        assert!(human.contains("Video encoders:"));
    }
}
