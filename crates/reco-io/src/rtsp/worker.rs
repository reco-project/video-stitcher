//! Cancellable RTSP/TCP decode worker delivering bounded timestamped images.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ffmpeg_next::{Dictionary, format};
use reco_core::source::{SourceError, Yuv420pData};

use super::{Image, Metadata, elapsed_us, read_error};
use crate::ffmpeg::decoder::{DecodeError, VideoDecoder};
use crate::ffmpeg::live_audio::LiveAudio;
use crate::live_sync::{QueuedItem, WorkerHandle};
use crate::source::{RtspConfig, RtspInput};

struct Deadline {
    start: Instant,
    at_us: AtomicU64,
    interrupted: Arc<AtomicBool>,
}

impl Deadline {
    fn arm(&self, timeout: Duration) {
        self.at_us.store(
            self.start
                .elapsed()
                .saturating_add(timeout)
                .as_micros()
                .min(u128::from(u64::MAX)) as u64,
            Ordering::Relaxed,
        );
    }

    fn expired(&self) -> bool {
        self.start.elapsed().as_micros() >= u128::from(self.at_us.load(Ordering::Relaxed))
    }

    fn cancelled(&self) -> bool {
        self.interrupted.load(Ordering::Relaxed)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode(
    camera: usize,
    input: RtspInput,
    config: RtspConfig,
    audio_target: Option<Arc<Mutex<Option<LiveAudio>>>>,
    handle: WorkerHandle<Image, Metadata>,
    interrupted: Arc<AtomicBool>,
    start: Instant,
    #[cfg(all(feature = "gpu", target_os = "linux"))] barrier: Arc<super::native::NativeBarrier>,
) -> Result<(), SourceError> {
    let capture_audio = audio_target.is_some();
    let control = Arc::new(Deadline {
        start,
        at_us: AtomicU64::new(0),
        interrupted,
    });
    control.arm(config.open_timeout);

    let cb_ctrl = control.clone();
    let cb_shared = handle.shared().clone();
    let cb_interrupt = move || cb_shared.is_stopped() || cb_ctrl.cancelled() || cb_ctrl.expired();

    let mut options = Dictionary::new();
    options.set("rtsp_transport", "tcp");
    options.set(
        "allowed_media_types",
        if capture_audio {
            "video+audio"
        } else {
            "video"
        },
    );
    options.set("analyzeduration", "100000");
    options.set("probesize", "1048576");
    options.set("fpsprobesize", "0");
    options.set("timeout", &config.read_timeout.as_micros().to_string());

    crate::init();
    let context = match format::input_with_interrupt_and_dictionary(
        Path::new(&input.url),
        cb_interrupt,
        options,
    ) {
        Ok(ctx) => ctx,
        Err(_) if control.cancelled() || handle.is_stopped() => return Ok(()),
        Err(err) => {
            return Err(read_error(format!(
                "RTSP input {camera} open failed: {err}"
            )));
        }
    };

    let audio = audio_target.and_then(|slot| {
        let a = LiveAudio::from_input(&context, input.timestamp_offset_us)?;
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(a.clone());
        Some(a)
    });
    let mut decoder = VideoDecoder::from_live_input(context, config.software_decode, audio)
        .map_err(|e| read_error(format!("RTSP input {camera} decoder: {e}")))?;

    #[cfg(all(feature = "gpu", target_os = "linux"))]
    let layout = barrier.negotiate(camera, &decoder, handle.shared(), || {
        control.cancelled() || control.expired() || handle.is_stopped()
    })?;

    let mut previous = None;
    loop {
        if handle.is_stopped() || control.cancelled() {
            return Ok(());
        }
        control.arm(if previous.is_none() {
            config.open_timeout.saturating_sub(start.elapsed())
        } else {
            config.read_timeout
        });

        let mut decode_image = || {
            #[cfg(all(feature = "gpu", target_os = "linux"))]
            if let super::native::Layout::Cuda(format) = layout {
                return decoder
                    .next_hw_frame()?
                    .map(|frame| {
                        let Some(frame) = frame.into_cuda() else {
                            return Err(DecodeError::ConversionError(
                                "RTSP native frame backend changed".into(),
                            ));
                        };
                        if frame.pixel_format != format {
                            return Err(DecodeError::ConversionError(
                                "RTSP native plane format changed".into(),
                            ));
                        }
                        Ok((
                            frame.timestamp_us,
                            (frame.width, frame.height),
                            Image::Cuda(Arc::new(frame)),
                        ))
                    })
                    .transpose();
            }
            decoder.next_frame().map(|opt| {
                opt.map(|f| {
                    let size = (f.width, f.height);
                    (
                        f.timestamp_us,
                        size,
                        Image::Host(Arc::new(Yuv420pData {
                            size,
                            y: f.y,
                            u: f.u,
                            v: f.v,
                        })),
                    )
                })
            })
        };

        let frame = match decode_image() {
            Ok(frame) => frame,
            Err(_) if control.cancelled() || handle.is_stopped() => return Ok(()),
            Err(DecodeError::MissingTimestamp)
                if previous.is_none() && start.elapsed() < config.open_timeout =>
            {
                continue;
            }
            Err(err) => {
                return Err(read_error(format!(
                    "RTSP input {camera} read failed: {err}"
                )));
            }
        };
        let Some((timestamp_us, size, image)) = frame else {
            return if control.cancelled() || handle.is_stopped() {
                Ok(())
            } else {
                Err(read_error(format!(
                    "RTSP input {camera} ended unexpectedly"
                )))
            };
        };
        let time_us = timestamp_us
            .checked_add(input.timestamp_offset_us)
            .ok_or_else(|| read_error(format!("RTSP input {camera} timestamp overflow")))?;
        if previous.is_some_and(|last| time_us <= last) {
            return Err(read_error(format!(
                "RTSP input {camera} presentation clock reset or stopped"
            )));
        }
        previous = Some(time_us);
        let arrived_us = elapsed_us(start)?;
        let meta = Metadata {
            size,
            full_range: decoder.is_full_range(),
            color_metadata: decoder.color_metadata(),
            first_time_us: time_us,
            first_arrived_us: arrived_us,
            rotation: decoder.rotation(),
        };
        if !handle.set_metadata_and_push(
            meta,
            QueuedItem {
                time_us,
                arrived_us: Some(arrived_us),
                image,
            },
        ) {
            return Ok(());
        }
    }
}
