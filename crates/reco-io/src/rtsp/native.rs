//! RTSP multi-camera native residency negotiation and batch staging via [`NativeDelivery`].

use std::sync::{Condvar, Mutex};
use std::time::Duration;

use reco_core::render::renderer::GpuPixelFormat;
use reco_core::source::{FrameSet, SourceError};

use super::{Image, Metadata, read_error};
use crate::ffmpeg::decoder::VideoDecoder;
use crate::ffmpeg::decoder::catalog::rtsp_zero_copy_path;
use crate::live_sync::{Capture, GroupShared};
use crate::zero_copy::{NativeDelivery, supports_native_planes};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Layout {
    Host,
    Cuda(GpuPixelFormat),
}

pub(super) struct NativeBarrier {
    requested: bool,
    device_features: reco_core::wgpu::Features,
    state: Mutex<(Vec<Option<Layout>>, Option<Layout>)>,
    wake: Condvar,
}

impl NativeBarrier {
    pub(super) fn new(
        cameras: usize,
        requested: bool,
        device_features: reco_core::wgpu::Features,
    ) -> Self {
        Self {
            requested,
            device_features,
            state: Mutex::new((vec![None; cameras], None)),
            wake: Condvar::new(),
        }
    }

    pub(super) fn resolved(&self) -> Option<Layout> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).1
    }

    /// Choose one residency for the entire source before any images are published.
    pub(super) fn negotiate(
        &self,
        camera: usize,
        decoder: &VideoDecoder,
        shared: &GroupShared<Image, Metadata>,
        cancelled: impl Fn() -> bool,
    ) -> Result<Layout, SourceError> {
        if !self.requested {
            return Ok(Layout::Host);
        }
        let format = decoder.pixel_format();
        let layout = match rtsp_zero_copy_path(decoder.backend()) {
            Some(spec)
                if !spec.requires_plane_feature_check
                    || supports_native_planes(self.device_features, format) =>
            {
                Layout::Cuda(format)
            }
            _ => Layout::Host,
        };
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.0[camera] = Some(layout);
        if guard.0.iter().all(Option::is_some) {
            guard.1 = Some(if guard.0.iter().all(|&l| l == Some(layout)) {
                layout
            } else {
                Layout::Host
            });
            self.wake.notify_all();
        }
        loop {
            if cancelled() {
                return Err(read_error("RTSP native opening interrupted or timed out"));
            }
            GroupShared::check_errors(&shared.lock())?;
            if let Some(delivery) = guard.1 {
                return Ok(delivery);
            }
            guard = self
                .wake
                .wait_timeout(guard, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

pub(super) fn stage_captures(
    delivery: &NativeDelivery,
    captures: &[Capture<Image>],
) -> Result<FrameSet, SourceError> {
    let frames = captures
        .iter()
        .map(|c| match &c.image {
            Image::Cuda(frame) => Ok(frame.as_ref()),
            Image::Host(_) => Err(read_error("RTSP native image residency changed")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    delivery.stage_rtsp_cuda(&frames).map_err(read_error)
}
