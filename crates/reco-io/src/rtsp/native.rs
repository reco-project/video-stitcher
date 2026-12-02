//! RTSP multi-camera native residency negotiation and batch staging via [`NativeDelivery`].

use super::*;
use crate::ffmpeg::decoder::VideoDecoder;
use crate::ffmpeg::decoder::catalog::rtsp_zero_copy_path;
use crate::zero_copy::{NativeDelivery, supports_native_planes};
use reco_core::render::renderer::GpuPixelFormat;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Layout {
    Host,
    Cuda(GpuPixelFormat),
}

/// Choose one residency for the entire source before any images are published.
pub(super) fn negotiate(
    shared: &Shared,
    camera: usize,
    decoder: &VideoDecoder,
    cancelled: impl Fn() -> bool,
) -> Result<Layout, SourceError> {
    if !shared.native_requested {
        return Ok(Layout::Host);
    }
    let format = decoder.pixel_format();
    let layout = match rtsp_zero_copy_path(decoder.backend()) {
        Some(spec)
            if !spec.requires_plane_feature_check
                || supports_native_planes(shared.device_features, format) =>
        {
            Layout::Cuda(format)
        }
        _ => Layout::Host,
    };
    let mut state = shared.lock();
    state.inputs[camera].layout = Some(layout);
    if state.inputs.iter().all(|input| input.layout.is_some()) {
        state.delivery = Some(
            if state
                .inputs
                .iter()
                .all(|input| input.layout == Some(layout))
            {
                layout
            } else {
                Layout::Host
            },
        );
        shared.wake.notify_all();
    }
    loop {
        if cancelled() {
            return Err(read_error("RTSP native opening interrupted or timed out"));
        }
        for input in &state.inputs {
            if let Some(Err(error)) = &input.terminal {
                return Err(error.clone());
            }
        }
        if let Some(delivery) = state.delivery {
            return Ok(delivery);
        }
        state = shared
            .wake
            .wait_timeout(state, Duration::from_millis(10))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

pub(super) fn stage_captures(
    delivery: &NativeDelivery,
    captures: &[Capture<Image>],
) -> Result<FrameSet, SourceError> {
    let frames = captures
        .iter()
        .map(|capture| match &capture.image {
            Image::Cuda(frame) => Ok(frame.as_ref()),
            Image::Host(_) => Err(read_error("RTSP native image residency changed")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    delivery.stage_rtsp_cuda(&frames).map_err(read_error)
}
