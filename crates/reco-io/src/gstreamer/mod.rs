//! GStreamer-based live stereo camera capture (V4L2, Jetson ISP/NVMM, AVFoundation, Media Foundation).

pub mod camera;
mod capture;
#[cfg(all(feature = "gpu", target_os = "linux"))]
mod nvmm;
