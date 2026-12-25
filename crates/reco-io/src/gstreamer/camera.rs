//! Unified stereo live camera capture via GStreamer (I420, NV12, and Jetson NVMM DMA-BUF).
//!
//! Powered by `CapturePair` and `live_sync`.
//! `tests::pipeline::bounded_live_reuse_survives_inference_lookahead_and_encoding` exercises
//! host I420/NV12 retention, capture identity, lookahead, and encoded output.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use gstreamer as gst;
use gstreamer_video::{self as gst_video, VideoFrameExt};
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

fn copy_video_plane(
    frame: &gst_video::VideoFrameRef<&gst::BufferRef>,
    plane_index: u32,
    row_bytes: usize,
    rows: usize,
) -> Result<Vec<u8>, SourceError> {
    let stride = *frame
        .plane_stride()
        .get(plane_index as usize)
        .ok_or_else(|| SourceError::Read {
            reason: format!("capture frame missing plane {plane_index}"),
        })?;
    let stride = usize::try_from(stride).map_err(|_| SourceError::Read {
        reason: format!("negative plane {plane_index} stride {stride} is unsupported"),
    })?;
    if stride < row_bytes {
        return Err(SourceError::Read {
            reason: format!("plane {plane_index} stride {stride} smaller than row {row_bytes}"),
        });
    }
    let plane = frame
        .plane_data(plane_index)
        .map_err(|_| SourceError::Read {
            reason: format!("capture frame plane {plane_index} unavailable"),
        })?;
    let required = rows
        .checked_sub(1)
        .and_then(|r| r.checked_mul(stride))
        .and_then(|n| n.checked_add(row_bytes))
        .ok_or_else(|| SourceError::Read {
            reason: "plane byte span overflow".into(),
        })?;
    if plane.len() < required {
        return Err(SourceError::Read {
            reason: format!(
                "plane {plane_index} buffer too small: {} < {required}",
                plane.len()
            ),
        });
    }
    if stride == row_bytes {
        return Ok(plane[..row_bytes * rows].to_vec());
    }
    let mut out = Vec::with_capacity(row_bytes * rows);
    for row in 0..rows {
        let start = row * stride;
        out.extend_from_slice(&plane[start..start + row_bytes]);
    }
    Ok(out)
}

fn validate_yuv420_dims(width: u32, height: u32) -> Result<(usize, usize), SourceError> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(SourceError::Read {
            reason: format!("YUV 4:2:0 dimensions must be positive and even, got {width}x{height}"),
        });
    }
    Ok((width as usize, height as usize))
}

fn map_video_frame(
    sample: &gst::Sample,
    expected_format: gst_video::VideoFormat,
    width: u32,
    height: u32,
) -> Result<gst_video::VideoFrameRef<&gst::BufferRef>, SourceError> {
    let caps = sample.caps().ok_or_else(|| SourceError::Read {
        reason: "capture sample has no caps".into(),
    })?;
    let info = gst_video::VideoInfo::from_caps(caps).map_err(|e| SourceError::Read {
        reason: format!("invalid capture video caps: {e}"),
    })?;
    if info.format() != expected_format || info.width() != width || info.height() != height {
        return Err(SourceError::Read {
            reason: format!(
                "unexpected capture layout: {:?} {}x{} (expected {expected_format:?} {width}x{height})",
                info.format(),
                info.width(),
                info.height()
            ),
        });
    }
    let buf = sample.buffer().ok_or_else(|| SourceError::Read {
        reason: "capture sample has no buffer".into(),
    })?;
    gst_video::VideoFrameRef::from_buffer_ref_readable(buf, &info).map_err(|_| SourceError::Read {
        reason: "capture video frame map failed".into(),
    })
}

fn extract_i420_sample(
    sample: &gst::Sample,
    width: u32,
    height: u32,
) -> Result<Yuv420pData, SourceError> {
    let (w, h) = validate_yuv420_dims(width, height)?;
    let frame = map_video_frame(sample, gst_video::VideoFormat::I420, width, height)?;
    let (cw, ch) = (w / 2, h / 2);
    Ok(Yuv420pData {
        size: (width, height),
        y: copy_video_plane(&frame, 0, w, h)?,
        u: copy_video_plane(&frame, 1, cw, ch)?,
        v: copy_video_plane(&frame, 2, cw, ch)?,
    })
}

fn extract_nv12_sample(
    sample: &gst::Sample,
    width: u32,
    height: u32,
) -> Result<Nv12Data, SourceError> {
    let (w, h) = validate_yuv420_dims(width, height)?;
    let frame = map_video_frame(sample, gst_video::VideoFormat::Nv12, width, height)?;
    Nv12Data::new(
        (width, height),
        copy_video_plane(&frame, 0, w, h)?,
        copy_video_plane(&frame, 1, w, h / 2)?,
    )
    .map_err(|e| SourceError::Read {
        reason: e.to_string(),
    })
}

enum CaptureKind {
    I420(CapturePair<Arc<Yuv420pData>>),
    Nv12(CapturePair<Arc<Nv12Data>>),
    #[cfg(all(feature = "gpu", target_os = "linux"))]
    Nvmm(CapturePair<DmaBufFrame>),
}

#[cfg(any(all(feature = "gpu", target_os = "linux"), test))]
fn nvmm_is_live(left_file: Option<&str>, right_file: Option<&str>) -> bool {
    left_file.is_none() && right_file.is_none()
}

/// Stereo GStreamer camera source (I420, NV12, or Jetson NVMM zero-copy).
pub struct GstreamerSource {
    kind: CaptureKind,
    info: SourceInfo,
    live: bool,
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
                let left_file = std::env::var("RECO_NVMM_LEFT").ok();
                let right_file = std::env::var("RECO_NVMM_RIGHT").ok();
                let live = nvmm_is_live(left_file.as_deref(), right_file.as_deref());
                let left = nvmm_pipeline(&config.left_device, config, left_file.as_deref())?;
                let right = nvmm_pipeline(&config.right_device, config, right_file.as_deref())?;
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
                    live,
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
                move |s| extract_nv12_sample(s, w, h).map(Arc::new),
                policy,
            )?)
        } else {
            CaptureKind::I420(CapturePair::start(
                [&left, &right],
                move |s| extract_i420_sample(s, w, h).map(Arc::new),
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
            live: true,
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

    fn is_live(&self) -> bool {
        self.live
    }

    #[cfg(feature = "gpu")]
    fn gpu_pixel_formats(&self) -> Vec<reco_core::render::renderer::GpuPixelFormat> {
        vec![reco_core::render::renderer::GpuPixelFormat::Nv12; self.info.stream_count()]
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
                        |s| extract_nv12_sample(s, 64, 32).map(Arc::new),
                        None,
                    )
                    .unwrap(),
                )
            } else {
                CaptureKind::I420(
                    CapturePair::start(
                        [&desc; 2],
                        |s| extract_i420_sample(s, 64, 32).map(Arc::new),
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
                live: true,
                interrupted: Arc::new(AtomicBool::new(false)),
            };
            for i in 0..2 {
                let f = src.next_frame().unwrap().unwrap();
                assert_eq!(f.pts_us, Some(i * 100_000));
                match f.images {
                    FrameSet::Yuv420p(v) => assert_eq!(v[0].y, vec![16; 64 * 32]),
                    FrameSet::Nv12(v) => assert_eq!(v[0].y_plane(), vec![16; 64 * 32].as_slice()),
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
        gst::init().unwrap();
        let (w, h) = (66u32, 34u32);

        // Custom GstVideoMeta strides (e.g. 80-byte NV12 pitch on 66x34 and 96/48-byte I420 pitches)
        // must be honored via VideoFrameRef instead of assuming default 4-byte alignment.
        {
            let stride = 80usize;
            let uv_offset = stride * h as usize;
            let mut raw = vec![0xEEu8; uv_offset + stride * (h as usize / 2)];
            for row in 0..h as usize {
                let start = row * stride;
                for col in 0..w as usize {
                    raw[start + col] = ((row + col) % 251) as u8;
                }
            }
            for row in 0..(h as usize / 2) {
                let start = uv_offset + row * stride;
                for col in 0..w as usize {
                    raw[start + col] = ((row * 3 + col + 17) % 251) as u8;
                }
            }
            let mut buf = gst::Buffer::from_mut_slice(raw);
            gst_video::VideoMeta::add_full(
                buf.get_mut().unwrap(),
                gst_video::VideoFrameFlags::empty(),
                gst_video::VideoFormat::Nv12,
                w,
                h,
                &[0, uv_offset],
                &[stride as i32, stride as i32],
            )
            .unwrap();
            let caps = gst_video::VideoInfo::builder(gst_video::VideoFormat::Nv12, w, h)
                .build()
                .unwrap()
                .to_caps()
                .unwrap();
            let sample = gst::Sample::builder().buffer(&buf).caps(&caps).build();
            let out = extract_nv12_sample(&sample, w, h).unwrap();
            assert!(out.is_packed());
            for row in 0..h as usize {
                for col in 0..w as usize {
                    assert_eq!(
                        out.y_plane()[row * w as usize + col],
                        ((row + col) % 251) as u8
                    );
                }
            }
            for row in 0..(h as usize / 2) {
                for col in 0..w as usize {
                    assert_eq!(
                        out.uv_plane()[row * w as usize + col],
                        ((row * 3 + col + 17) % 251) as u8
                    );
                }
            }
            // Mismatched format or odd dimensions are rejected cleanly.
            assert!(extract_i420_sample(&sample, w, h).is_err());
            assert!(extract_nv12_sample(&sample, 63, 34).is_err());
            assert!(extract_nv12_sample(&sample, 0, 34).is_err());
        }
        {
            let (y_stride, uv_stride) = (96usize, 48usize);
            let u_offset = y_stride * h as usize;
            let v_offset = u_offset + uv_stride * (h as usize / 2);
            let mut raw = vec![0xCCu8; v_offset + uv_stride * (h as usize / 2)];
            for row in 0..h as usize {
                raw[row * y_stride..row * y_stride + w as usize].fill((row + 10) as u8);
            }
            for row in 0..(h as usize / 2) {
                raw[u_offset + row * uv_stride..u_offset + row * uv_stride + (w as usize / 2)]
                    .fill((row + 80) as u8);
                raw[v_offset + row * uv_stride..v_offset + row * uv_stride + (w as usize / 2)]
                    .fill((row + 160) as u8);
            }
            let mut buf = gst::Buffer::from_mut_slice(raw);
            gst_video::VideoMeta::add_full(
                buf.get_mut().unwrap(),
                gst_video::VideoFrameFlags::empty(),
                gst_video::VideoFormat::I420,
                w,
                h,
                &[0, u_offset, v_offset],
                &[y_stride as i32, uv_stride as i32, uv_stride as i32],
            )
            .unwrap();
            let caps = gst_video::VideoInfo::builder(gst_video::VideoFormat::I420, w, h)
                .build()
                .unwrap()
                .to_caps()
                .unwrap();
            let sample = gst::Sample::builder().buffer(&buf).caps(&caps).build();
            let out = extract_i420_sample(&sample, w, h).unwrap();
            for row in 0..h as usize {
                assert!(
                    out.y[row * w as usize..(row + 1) * w as usize]
                        .iter()
                        .all(|&b| b == (row + 10) as u8)
                );
            }
            for row in 0..(h as usize / 2) {
                let cw = w as usize / 2;
                assert!(
                    out.u[row * cw..(row + 1) * cw]
                        .iter()
                        .all(|&b| b == (row + 80) as u8)
                );
                assert!(
                    out.v[row * cw..(row + 1) * cw]
                        .iter()
                        .all(|&b| b == (row + 160) as u8)
                );
            }
        }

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
                            move |s| extract_nv12_sample(s, width, height).map(Arc::new),
                            None,
                        )
                        .unwrap(),
                    )
                } else {
                    CaptureKind::I420(
                        CapturePair::start(
                            [&desc; 2],
                            move |s| extract_i420_sample(s, width, height).map(Arc::new),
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
                    live: true,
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
                        assert_eq!(p.y_plane().len(), (width * height) as usize);
                        assert_eq!(p.uv_plane().len(), (width * (height / 2)) as usize);
                        assert!(
                            p.y_plane().iter().all(|&b| b == p.y_plane()[0]),
                            "{width}x{height} NV12 Y drifted"
                        );
                        let (u0, v0) = (p.uv_plane()[0], p.uv_plane()[1]);
                        assert!(
                            p.uv_plane().chunks_exact(2).all(|uv| uv == [u0, v0]),
                            "{width}x{height} NV12 UV drifted"
                        );
                        assert!(v0 > 180 && u0 < 110, "unexpected red chroma ({u0}, {v0})");
                    }
                    _ => panic!("expected host planes"),
                }
            }
        }
    }

    #[test]
    fn recorded_nvmm_inputs_report_non_live_capture_clock() {
        assert!(nvmm_is_live(None, None));
        assert!(!nvmm_is_live(Some("/tmp/left.mp4"), None));
        assert!(!nvmm_is_live(None, Some("/tmp/right.mp4")));
        assert!(!nvmm_is_live(Some("/tmp/left.mp4"), Some("/tmp/right.mp4")));

        let desc = "videotestsrc num-buffers=1 pattern=black ! video/x-raw,format=NV12,width=64,height=32,framerate=10/1 ! appsink name=sink sync=false";
        let make = |live: bool| GstreamerSource {
            kind: CaptureKind::Nv12(
                CapturePair::start(
                    [desc; 2],
                    |s| extract_nv12_sample(s, 64, 32).map(Arc::new),
                    None,
                )
                .unwrap(),
            ),
            info: SourceInfo {
                layout: StreamLayout::separate(vec![(64, 32); 2]),
                fps: 10.0,
                fps_rational: Some((10, 1)),
                total_frames: None,
            },
            live,
            interrupted: Arc::new(AtomicBool::new(false)),
        };
        let mut live_src = make(true);
        let mut recorded_src = make(false);
        assert!(live_src.is_live());
        assert!(!recorded_src.is_live());
        let _ = live_src.stop();
        let _ = recorded_src.stop();
    }
}
