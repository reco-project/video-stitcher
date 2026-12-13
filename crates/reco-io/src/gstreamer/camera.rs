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

fn copy_strided_plane(
    src: &[u8],
    offset: usize,
    stride: usize,
    row_bytes: usize,
    rows: usize,
) -> Vec<u8> {
    if stride == row_bytes {
        return src[offset..offset + row_bytes * rows].to_vec();
    }
    let mut out = Vec::with_capacity(row_bytes * rows);
    for row in 0..rows {
        let start = offset + row * stride;
        out.extend_from_slice(&src[start..start + row_bytes]);
    }
    out
}

fn validate_yuv420_dims(width: u32, height: u32) -> Result<(usize, usize), SourceError> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(SourceError::Read {
            reason: format!("YUV 4:2:0 dimensions must be positive and even, got {width}x{height}"),
        });
    }
    Ok((width as usize, height as usize))
}

fn extract_i420(data: &[u8], width: u32, height: u32) -> Result<Yuv420pData, SourceError> {
    let (w, h) = validate_yuv420_dims(width, height)?;
    let (cw, ch) = (w / 2, h / 2);
    // GStreamer's default I420 layout aligns both luma and chroma row strides to 4 bytes.
    let y_stride = w.next_multiple_of(4);
    let uv_stride = cw.next_multiple_of(4);
    let padded_y = y_stride * h;
    let padded_uv = uv_stride * ch;
    let padded_len = padded_y + 2 * padded_uv;
    let packed_y = w * h;
    let packed_uv = cw * ch;
    let packed_len = packed_y + 2 * packed_uv;

    let (y_s, uv_s, u_off, v_off) = if data.len() >= padded_len {
        (y_stride, uv_stride, padded_y, padded_y + padded_uv)
    } else if data.len() == packed_len {
        (w, cw, packed_y, packed_y + packed_uv)
    } else {
        return Err(SourceError::Read {
            reason: format!("buffer too small: {} < {}", data.len(), padded_len),
        });
    };

    Ok(Yuv420pData {
        size: (width, height),
        y: copy_strided_plane(data, 0, y_s, w, h),
        u: copy_strided_plane(data, u_off, uv_s, cw, ch),
        v: copy_strided_plane(data, v_off, uv_s, cw, ch),
    })
}

fn extract_nv12(data: &[u8], width: u32, height: u32) -> Result<Nv12Data, SourceError> {
    let (w, h) = validate_yuv420_dims(width, height)?;
    let ch = h / 2;
    // GStreamer's default NV12 layout aligns Y and interleaved UV row strides to 4 bytes.
    let stride = w.next_multiple_of(4);
    let padded_y = stride * h;
    let padded_uv = stride * ch;
    let padded_len = padded_y + padded_uv;
    let packed_y = w * h;
    let packed_uv = w * ch;
    let packed_len = packed_y + packed_uv;

    let (s, uv_off) = if data.len() >= padded_len {
        (stride, padded_y)
    } else if data.len() == packed_len {
        (w, packed_y)
    } else {
        return Err(SourceError::Read {
            reason: format!("NV12 buffer too small: {} < {}", data.len(), padded_len),
        });
    };

    Ok(Nv12Data {
        size: (width, height),
        y: copy_strided_plane(data, 0, s, w, h),
        uv: copy_strided_plane(data, uv_off, s, w, ch),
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

    #[test]
    fn padded_stride_i420_and_nv12_extract_cleanly() {
        // Odd and zero dimensions are rejected cleanly.
        assert!(extract_i420(&[0u8; 64], 63, 32).is_err());
        assert!(extract_nv12(&[0u8; 64], 64, 31).is_err());
        assert!(extract_i420(&[0u8; 64], 0, 32).is_err());

        // Tightly packed non-mod4 synthetic buffers still decode accurately.
        let (w, h) = (66u32, 34u32);
        let packed_i420 = [
            vec![42u8; (w * h) as usize],
            vec![99u8; ((w / 2) * (h / 2)) as usize],
            vec![177u8; ((w / 2) * (h / 2)) as usize],
        ]
        .concat();
        let out = extract_i420(&packed_i420, w, h).unwrap();
        assert_eq!(out.y, vec![42u8; (w * h) as usize]);
        assert_eq!(out.u, vec![99u8; ((w / 2) * (h / 2)) as usize]);
        assert_eq!(out.v, vec![177u8; ((w / 2) * (h / 2)) as usize]);

        let packed_nv12 = [
            vec![55u8; (w * h) as usize],
            vec![201u8; (w * (h / 2)) as usize],
        ]
        .concat();
        let out = extract_nv12(&packed_nv12, w, h).unwrap();
        assert_eq!(out.y, vec![55u8; (w * h) as usize]);
        assert_eq!(out.uv, vec![201u8; (w * (h / 2)) as usize]);

        // Live GStreamer videotestsrc buffers at non-mod4 (66x34) and mod4/non-mod8 (68x34)
        // widths have 4-byte-aligned plane strides; extracted planes must have zero stride drift.
        for (width, height) in [(66u32, 34u32), (68u32, 34u32)] {
            for (fmt, is_nv12) in [("I420", false), ("NV12", true)] {
                let desc = format!(
                    "videotestsrc num-buffers=1 pattern=solid-color foreground-color=0xffff0000 ! \
                     video/x-raw,format={fmt},width={width},height={height},framerate=10/1 ! \
                     appsink name=sink sync=false"
                );
                let kind = if is_nv12 {
                    CaptureKind::Nv12(
                        CapturePair::start(
                            [&desc; 2],
                            move |s| extract_sample(s, width, height, extract_nv12).map(Arc::new),
                            None,
                        )
                        .unwrap(),
                    )
                } else {
                    CaptureKind::I420(
                        CapturePair::start(
                            [&desc; 2],
                            move |s| extract_sample(s, width, height, extract_i420).map(Arc::new),
                            None,
                        )
                        .unwrap(),
                    )
                };
                let mut src = GstreamerSource {
                    kind,
                    info: SourceInfo {
                        layout: StreamLayout::separate(vec![(width, height); 2]),
                        fps: 10.0,
                        fps_rational: Some((10, 1)),
                        total_frames: None,
                    },
                    interrupted: Arc::new(AtomicBool::new(false)),
                };
                let f = src.next_frame().unwrap().unwrap();
                match f.images {
                    FrameSet::Yuv420p(v) => {
                        let p = &v[0];
                        assert_eq!(p.y.len(), (width * height) as usize);
                        assert_eq!(p.u.len(), ((width / 2) * (height / 2)) as usize);
                        assert_eq!(p.v.len(), ((width / 2) * (height / 2)) as usize);
                        assert!(
                            p.y.iter().all(|&b| b == p.y[0]),
                            "{width}x{height} I420 Y drifted"
                        );
                        assert!(
                            p.u.iter().all(|&b| b == p.u[0]),
                            "{width}x{height} I420 U drifted"
                        );
                        assert!(
                            p.v.iter().all(|&b| b == p.v[0]),
                            "{width}x{height} I420 V drifted"
                        );
                        // Solid red has high V and low U, proving plane offsets did not cross planes.
                        assert!(
                            p.v[0] > 180 && p.u[0] < 110,
                            "unexpected red chroma ({}, {})",
                            p.u[0],
                            p.v[0]
                        );
                    }
                    FrameSet::Nv12(v) => {
                        let p = &v[0];
                        assert_eq!(p.y.len(), (width * height) as usize);
                        assert_eq!(p.uv.len(), (width * (height / 2)) as usize);
                        assert!(
                            p.y.iter().all(|&b| b == p.y[0]),
                            "{width}x{height} NV12 Y drifted"
                        );
                        let (u0, v0) = (p.uv[0], p.uv[1]);
                        assert!(
                            p.uv.chunks_exact(2).all(|uv| uv == [u0, v0]),
                            "{width}x{height} NV12 UV drifted"
                        );
                        assert!(v0 > 180 && u0 < 110, "unexpected red chroma ({u0}, {v0})");
                    }
                    _ => panic!("expected host planes"),
                }
            }
        }
    }
}
