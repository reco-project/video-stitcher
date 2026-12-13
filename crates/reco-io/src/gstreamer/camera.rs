//! Unified stereo live camera capture via GStreamer (I420, NV12, and Jetson NVMM DMA-BUF).
//!
//! Powered by `CapturePair` and `live_sync`.
//! `tests::pipeline::bounded_live_reuse_survives_inference_lookahead_and_encoding` exercises
//! host I420/NV12 retention, capture identity, lookahead, and encoded output.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use gstreamer as gst;
#[cfg(all(feature = "gpu", target_os = "linux"))]
use reco_core::source::DmaBufFrame;
use reco_core::source::{
    FrameSet, FrameSource, Nv12Data, SourceError, SourceFrame, SourceInfo, StreamLayout,
    Yuv420pData,
};

use super::capture::CapturePair;
use crate::source::{GstreamerConfig, GstreamerPixelFormat, is_tegra};

/// Validate a device string before interpolating it into a GStreamer pipeline description.
pub(super) fn validate_device_string(device: &str) -> Result<(), String> {
    if is_tegra() || cfg!(target_os = "macos") || cfg!(target_os = "windows") {
        if !device.is_empty() && device.chars().all(|c| c.is_ascii_digit()) {
            Ok(())
        } else {
            Err(format!(
                "invalid device string {device:?}: expected a numeric index (e.g. \"0\")"
            ))
        }
    } else {
        let valid = device.starts_with("/dev/video")
            && device.len() > "/dev/video".len()
            && device["/dev/video".len()..]
                .chars()
                .all(|c| c.is_ascii_digit());
        if valid {
            Ok(())
        } else {
            Err(format!(
                "invalid device string {device:?}: expected a V4L2 path like \"/dev/video0\""
            ))
        }
    }
}

fn host_pipeline(
    device: &str,
    config: &GstreamerConfig,
    fmt_str: &str,
) -> Result<String, SourceError> {
    validate_device_string(device).map_err(|reason| SourceError::Init {
        path: device.into(),
        reason,
    })?;
    if config.fps == 0 || config.fps > i32::MAX as u32 {
        return Err(SourceError::Init {
            path: device.into(),
            reason: "capture frame rate must be in 1..=i32::MAX".into(),
        });
    }
    let (w, h, fps) = (config.width, config.height, config.fps);
    Ok(if is_tegra() {
        let opts = std::env::var("RECO_NVARGUS_OPTS").unwrap_or_default();
        format!(
            "nvarguscamerasrc sensor-id={device} {opts} ! \
             video/x-raw(memory:NVMM),width={w},height={h},format=NV12,framerate={fps}/1 ! \
             nvvidconv ! video/x-raw,format={fmt_str} ! \
             appsink name=sink emit-signals=false sync=false"
        )
    } else if cfg!(target_os = "macos") {
        format!(
            "avfvideosrc device-index={device} ! \
             video/x-raw,width={w},height={h},framerate={fps}/1 ! \
             videoconvert ! video/x-raw,format={fmt_str} ! \
             appsink name=sink emit-signals=false sync=false"
        )
    } else if cfg!(target_os = "windows") {
        format!(
            "mfvideosrc device-index={device} ! \
             video/x-raw,width={w},height={h},framerate={fps}/1 ! \
             videoconvert ! video/x-raw,format={fmt_str} ! \
             appsink name=sink emit-signals=false sync=false"
        )
    } else {
        format!(
            "v4l2src device={device} ! \
             video/x-raw,width={w},height={h},framerate={fps}/1 ! \
             videoconvert ! video/x-raw,format={fmt_str} ! \
             appsink name=sink emit-signals=false sync=false"
        )
    })
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
fn nvmm_pipeline(
    device: &str,
    config: &GstreamerConfig,
    file: Option<&str>,
) -> Result<String, SourceError> {
    let err = |reason: String| SourceError::Init {
        path: device.into(),
        reason,
    };
    if let Some(path) = file {
        if config.synchronization.is_some() {
            return Err(err(
                "recorded NVMM inputs cannot use live synchronization".into()
            ));
        }
        let path = path.replace('\\', "\\\\").replace('"', "\\\"");
        return Ok(format!(
            "filesrc location=\"{path}\" ! qtdemux ! h264parse ! nvv4l2decoder ! \
             video/x-raw(memory:NVMM),format=NV12 ! appsink name=sink sync=false"
        ));
    }
    validate_device_string(device).map_err(err)?;
    let opts = std::env::var("RECO_NVARGUS_OPTS").unwrap_or_default();
    Ok(format!(
        "nvarguscamerasrc sensor-id={device} {opts} ! \
         video/x-raw(memory:NVMM),width={},height={},format=NV12,framerate={}/1 ! \
         appsink name=sink sync=false",
        config.width, config.height, config.fps
    ))
}

fn extract_i420(data: &[u8], width: u32, height: u32) -> Result<Yuv420pData, SourceError> {
    let y_len = (width * height) as usize;
    let uv_len = ((width / 2) * (height / 2)) as usize;
    if data.len() < y_len + 2 * uv_len {
        return Err(SourceError::Read {
            reason: format!("buffer too small: {} < {}", data.len(), y_len + 2 * uv_len),
        });
    }
    Ok(Yuv420pData {
        size: (width, height),
        y: data[..y_len].to_vec(),
        u: data[y_len..y_len + uv_len].to_vec(),
        v: data[y_len + uv_len..y_len + 2 * uv_len].to_vec(),
    })
}

fn extract_nv12(data: &[u8], width: u32, height: u32) -> Result<Nv12Data, SourceError> {
    let y_len = (width * height) as usize;
    let uv_len = (width * (height / 2)) as usize;
    if data.len() < y_len + uv_len {
        return Err(SourceError::Read {
            reason: format!("NV12 buffer too small: {} < {}", data.len(), y_len + uv_len),
        });
    }
    Ok(Nv12Data {
        size: (width, height),
        y: data[..y_len].to_vec(),
        uv: data[y_len..y_len + uv_len].to_vec(),
    })
}

fn extract_sample<T>(
    sample: &gst::Sample,
    width: u32,
    height: u32,
    extract: fn(&[u8], u32, u32) -> Result<T, SourceError>,
) -> Result<T, SourceError> {
    let buf = sample.buffer().ok_or_else(|| SourceError::Read {
        reason: "capture sample has no buffer".into(),
    })?;
    let map = buf.map_readable().map_err(|e| SourceError::Read {
        reason: format!("capture buffer map failed: {e}"),
    })?;
    extract(map.as_slice(), width, height)
}

enum CaptureKind {
    I420(CapturePair<Arc<Yuv420pData>>),
    Nv12(CapturePair<Arc<Nv12Data>>),
    #[cfg(all(feature = "gpu", target_os = "linux"))]
    Nvmm(CapturePair<DmaBufFrame>),
}

/// Stereo live GStreamer camera source (I420, NV12, or Jetson NVMM zero-copy).
pub struct GstreamerSource {
    kind: CaptureKind,
    info: SourceInfo,
    interrupted: Arc<AtomicBool>,
}

impl GstreamerSource {
    /// Open stereo GStreamer capture according to `config` and `zero_copy`.
    pub fn open(
        config: &GstreamerConfig,
        zero_copy: bool,
        interrupted: Arc<AtomicBool>,
    ) -> Result<Self, SourceError> {
        let want_nvmm = match config.pixel_format {
            GstreamerPixelFormat::Nvmm => true,
            GstreamerPixelFormat::Auto => is_tegra() && zero_copy,
            GstreamerPixelFormat::I420 | GstreamerPixelFormat::Nv12 => false,
        };
        let policy = config.synchronization.map(|p| (p, config.fps));
        let (w, h) = (config.width, config.height);

        if want_nvmm {
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            {
                let left = nvmm_pipeline(
                    &config.left_device,
                    config,
                    std::env::var("RECO_NVMM_LEFT").ok().as_deref(),
                )?;
                let right = nvmm_pipeline(
                    &config.right_device,
                    config,
                    std::env::var("RECO_NVMM_RIGHT").ok().as_deref(),
                )?;
                let pair =
                    CapturePair::start([&left, &right], super::nvmm::extract_sample, policy)?;
                return Ok(Self {
                    kind: CaptureKind::Nvmm(pair),
                    info: SourceInfo {
                        layout: StreamLayout::separate(vec![(w, h); 2]),
                        fps: f64::from(config.fps),
                        fps_rational: None,
                        total_frames: None,
                    },
                    interrupted,
                });
            }
            #[cfg(not(all(feature = "gpu", target_os = "linux")))]
            if config.pixel_format == GstreamerPixelFormat::Nvmm {
                return Err(SourceError::Init {
                    path: "GStreamer NVMM capture".into(),
                    reason:
                        "NVMM zero-copy requires Linux with Cargo features `gstreamer` and `gpu`"
                            .into(),
                });
            }
        }

        let want_nv12 = match config.pixel_format {
            GstreamerPixelFormat::Nv12 => true,
            GstreamerPixelFormat::Auto => is_tegra(),
            GstreamerPixelFormat::I420 | GstreamerPixelFormat::Nvmm => false,
        };
        let fmt_str = if want_nv12 { "NV12" } else { "I420" };
        let left = host_pipeline(&config.left_device, config, fmt_str)?;
        let right = host_pipeline(&config.right_device, config, fmt_str)?;
        let kind = if want_nv12 {
            CaptureKind::Nv12(CapturePair::start(
                [&left, &right],
                move |s| extract_sample(s, w, h, extract_nv12).map(Arc::new),
                policy,
            )?)
        } else {
            CaptureKind::I420(CapturePair::start(
                [&left, &right],
                move |s| extract_sample(s, w, h, extract_i420).map(Arc::new),
                policy,
            )?)
        };
        Ok(Self {
            kind,
            info: SourceInfo {
                layout: StreamLayout::separate(vec![(w, h); 2]),
                fps: f64::from(config.fps),
                fps_rational: Some((config.fps as i32, 1)),
                total_frames: None,
            },
            interrupted,
        })
    }

    /// Human-readable description of the active capture format.
    pub fn decode_mode(&self) -> &'static str {
        match &self.kind {
            CaptureKind::I420(_) => "GStreamer I420",
            CaptureKind::Nv12(_) => "GStreamer NV12",
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            CaptureKind::Nvmm(_) => "GStreamer NVMM zero-copy",
        }
    }

    /// Stop the capture pipeline and join both workers.
    pub fn stop(&mut self) -> Result<(), SourceError> {
        match &mut self.kind {
            CaptureKind::I420(p) => p.stop(),
            CaptureKind::Nv12(p) => p.stop(),
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            CaptureKind::Nvmm(p) => p.stop(),
        }
    }
}

impl FrameSource for GstreamerSource {
    fn info(&self) -> SourceInfo {
        self.info.clone()
    }

    #[cfg(feature = "gpu")]
    fn input_format(&self) -> reco_core::render::renderer::InputFormat {
        match &self.kind {
            CaptureKind::Nv12(_) => reco_core::render::renderer::InputFormat::Nv12,
            _ => reco_core::render::renderer::InputFormat::Yuv420p,
        }
    }

    fn is_gpu_resident(&self) -> bool {
        #[cfg(all(feature = "gpu", target_os = "linux"))]
        return matches!(&self.kind, CaptureKind::Nvmm(_));
        #[cfg(not(all(feature = "gpu", target_os = "linux")))]
        false
    }

    #[cfg(feature = "gpu")]
    fn gpu_pixel_format(&self) -> reco_core::render::renderer::GpuPixelFormat {
        reco_core::render::renderer::GpuPixelFormat::Nv12
    }

    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        match &mut self.kind {
            CaptureKind::I420(p) => p.next(&self.interrupted).map(|opt| {
                opt.map(|pair| SourceFrame {
                    images: FrameSet::Yuv420p(pair.images.into_iter().collect()),
                    pts_us: Some(pair.pts_us),
                    capture: Some(pair.capture),
                })
            }),
            CaptureKind::Nv12(p) => p.next(&self.interrupted).map(|opt| {
                opt.map(|pair| SourceFrame {
                    images: FrameSet::Nv12(pair.images.into_iter().collect()),
                    pts_us: Some(pair.pts_us),
                    capture: Some(pair.capture),
                })
            }),
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            CaptureKind::Nvmm(p) => p.next(&self.interrupted).map(|opt| {
                opt.map(|pair| SourceFrame {
                    images: FrameSet::Native(reco_core::source::NativeFrameSet::DmaBuf(
                        pair.images.into(),
                    )),
                    pts_us: Some(pair.pts_us),
                    capture: Some(pair.capture),
                })
            }),
        }
    }

    fn is_exhausted(&self) -> bool {
        match &self.kind {
            CaptureKind::I420(p) => p.is_stopped(),
            CaptureKind::Nv12(p) => p.is_stopped(),
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            CaptureKind::Nvmm(p) => p.is_stopped(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "ffmpeg")]
    mod pipeline;

    #[test]
    fn host_formats_deliver_planes_and_report_errors_and_exhaustion() {
        for (fmt, is_nv12) in [("I420", false), ("NV12", true)] {
            let desc = format!(
                "videotestsrc num-buffers=2 pattern=black ! video/x-raw,format={fmt},width=64,height=32,framerate=10/1 ! appsink name=sink sync=false"
            );
            let kind = if is_nv12 {
                CaptureKind::Nv12(
                    CapturePair::start(
                        [&desc; 2],
                        |s| extract_sample(s, 64, 32, extract_nv12).map(Arc::new),
                        None,
                    )
                    .unwrap(),
                )
            } else {
                CaptureKind::I420(
                    CapturePair::start(
                        [&desc; 2],
                        |s| extract_sample(s, 64, 32, extract_i420).map(Arc::new),
                        None,
                    )
                    .unwrap(),
                )
            };
            let mut src = GstreamerSource {
                kind,
                info: SourceInfo {
                    layout: StreamLayout::separate(vec![(64, 32); 2]),
                    fps: 10.0,
                    fps_rational: Some((10, 1)),
                    total_frames: None,
                },
                interrupted: Arc::new(AtomicBool::new(false)),
            };
            for i in 0..2 {
                let f = src.next_frame().unwrap().unwrap();
                assert_eq!(f.pts_us, Some(i * 100_000));
                match f.images {
                    FrameSet::Yuv420p(v) => assert_eq!(v[0].y, vec![16; 64 * 32]),
                    FrameSet::Nv12(v) => assert_eq!(v[0].y, vec![16; 64 * 32]),
                    _ => panic!("expected host planes"),
                }
            }
            assert!(src.next_frame().unwrap().is_none());
            assert!(src.is_exhausted());
        }

        // Invalid device strings are rejected cleanly without becoming EOF.
        let cfg = GstreamerConfig {
            width: 64,
            height: 32,
            fps: 30,
            left_device: "invalid-device".into(),
            right_device: "invalid-device".into(),
            synchronization: None,
            pixel_format: GstreamerPixelFormat::I420,
        };
        assert!(GstreamerSource::open(&cfg, false, Arc::new(AtomicBool::new(false))).is_err());

        #[cfg(target_os = "linux")]
        if !is_tegra() {
            assert!(validate_device_string("/dev/video0").is_ok());
            for bad in [
                "",
                "/dev/video",
                "/dev/video0 ! fakesrc",
                "0",
                "/dev/../etc/passwd",
            ] {
                assert!(validate_device_string(bad).is_err(), "{bad}");
            }
        }
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            assert!(validate_device_string("0").is_ok());
            for bad in ["", "cam0", "0 ! fakesrc", "/dev/video0"] {
                assert!(validate_device_string(bad).is_err(), "{bad}");
            }
        }

        #[cfg(all(feature = "gpu", target_os = "linux"))]
        {
            let mut nvmm_cfg = GstreamerConfig {
                width: 64,
                height: 32,
                fps: 30,
                left_device: "0".into(),
                right_device: "1".into(),
                synchronization: Some(crate::frame_sync::Config {
                    wait_us: 20_000,
                    skew_us: 20_000,
                    max_age_us: 150_000,
                    capacity: 2,
                }),
                pixel_format: GstreamerPixelFormat::Nvmm,
            };
            assert!(nvmm_pipeline("0", &nvmm_cfg, Some("rec.mp4")).is_err());
            nvmm_cfg.synchronization = None;
            assert!(nvmm_pipeline("0", &nvmm_cfg, Some("rec.mp4")).is_ok());
        }
    }
}
