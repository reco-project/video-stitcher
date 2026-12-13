//! Shared-clock stereo GStreamer capture powered by `live_sync`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app::AppSink;
use reco_core::source::{CaptureTiming, SourceError};

use crate::live_sync::{
    Config, GroupShared, PlayoutSync, PollStep, QueueMode, QueuedItem, WorkerGroup,
};

struct Capture {
    pipeline: gst::Pipeline,
    sinks: [AppSink; 2],
    bus: gst::Bus,
}

impl Capture {
    fn start(descriptions: [&str; 2]) -> Result<Self, SourceError> {
        let init_err = |reason: String| SourceError::Init {
            path: "capture".into(),
            reason,
        };
        gst::init().map_err(|e| init_err(e.to_string()))?;
        let pipeline = gst::Pipeline::new();
        let branch = |desc: &str, label: &str| -> Result<AppSink, SourceError> {
            let err = |reason: String| SourceError::Init {
                path: label.into(),
                reason,
            };
            let bin =
                gst::parse::bin_from_description(desc, false).map_err(|e| err(e.to_string()))?;
            bin.set_property("name", label);
            let sink = bin
                .by_name("sink")
                .and_then(|e| e.downcast::<AppSink>().ok())
                .ok_or_else(|| err("capture appsink not found".into()))?;
            sink.set_max_buffers(2);
            sink.set_drop(true);
            sink.set_property("enable-last-sample", false);
            sink.set_property("async", false);
            sink.set_wait_on_eos(false);
            pipeline.add(&bin).map_err(|e| err(e.to_string()))?;
            Ok(sink)
        };
        let sinks = [
            branch(descriptions[0], "left")?,
            branch(descriptions[1], "right")?,
        ];
        let bus = pipeline
            .bus()
            .ok_or_else(|| init_err("capture bus not found".into()))?;
        let capture = Self {
            pipeline,
            sinks,
            bus,
        };
        capture
            .pipeline
            .set_state(gst::State::Playing)
            .map_err(|e| {
                capture
                    .check_error()
                    .err()
                    .unwrap_or_else(|| init_err(format!("start capture: {e}")))
            })?;
        Ok(capture)
    }

    fn check_error(&self) -> Result<(), SourceError> {
        if let Some(msg) = self
            .bus
            .pop_filtered(&[gst::MessageType::Error, gst::MessageType::ClockLost])
        {
            return match msg.view() {
                gst::MessageView::Error(e) => Err(SourceError::Read {
                    reason: format!(
                        "{}: {} ({:?})",
                        e.src().map(|s| s.path_string()).unwrap_or_default(),
                        e.error(),
                        e.debug()
                    ),
                }),
                gst::MessageView::ClockLost(_) => Err(SourceError::Read {
                    reason: "capture clock lost; reopen the source".into(),
                }),
                _ => unreachable!(),
            };
        }
        Ok(())
    }

    fn stop(&self) -> Result<(), SourceError> {
        self.pipeline
            .set_state(gst::State::Null)
            .map(|_| ())
            .map_err(|e| SourceError::Read {
                reason: format!("stop capture: {e}"),
            })
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if let Err(e) = self.stop() {
            log::error!("{e}");
        }
    }
}

#[cfg_attr(test, derive(Debug))]
pub(super) struct CapturedPair<T> {
    pub images: [T; 2],
    pub pts_us: i64,
    pub capture: CaptureTiming,
}

fn sample_time_us(sample: &gst::Sample) -> Result<i64, SourceError> {
    sample
        .buffer()
        .and_then(|buf| {
            sample
                .segment()?
                .downcast_ref::<gst::ClockTime>()?
                .to_running_time(buf.pts())
        })
        .and_then(|t| i64::try_from(t.useconds()).ok())
        .ok_or_else(|| SourceError::Read {
            reason: "capture sample has no representable running-time timestamp".into(),
        })
}

fn clock_us(pipeline: &gst::Pipeline) -> Result<i64, SourceError> {
    pipeline
        .current_running_time()
        .and_then(|t| i64::try_from(t.useconds()).ok())
        .ok_or_else(|| SourceError::Read {
            reason: "capture has no representable running clock".into(),
        })
}

pub(super) struct CapturePair<T: Send + 'static> {
    capture: Capture,
    workers: WorkerGroup<T>,
    playout: Option<PlayoutSync<T>>,
    origin_us: Option<i64>,
    stopped: bool,
}

impl<T: Clone + Send + 'static> CapturePair<T> {
    pub(super) fn start(
        descriptions: [&str; 2],
        extract: impl Fn(&gst::Sample) -> Result<T, SourceError> + Clone + Send + 'static,
        policy: Option<(Config, u32)>,
    ) -> Result<Self, SourceError> {
        let playout = policy
            .map(|(cfg, fps)| PlayoutSync::new(2, cfg, (fps, 1)))
            .transpose()?;
        let synced = playout.is_some();
        let capture = Capture::start(descriptions)?;
        let mut workers = WorkerGroup::<T>::new(2, QueueMode::Backpressure(2));

        for (cam, (sink, label)) in capture.sinks.iter().zip(["left", "right"]).enumerate() {
            let sink = sink.clone();
            let extract = extract.clone();
            let pipeline = capture.pipeline.clone();
            if let Err(err) = workers.spawn(cam, format!("capture_{label}"), label, move |handle| {
                let mut prev_time = None;
                while let Ok(sample) = sink.pull_sample() {
                    let item = (|| -> Result<QueuedItem<T>, SourceError> {
                        let pts_us = sample_time_us(&sample)?;
                        if prev_time.is_some_and(|p| pts_us <= p) {
                            return Err(SourceError::Read {
                                reason:
                                    "capture timeline reset or did not advance; reopen the source"
                                        .into(),
                            });
                        }
                        prev_time = Some(pts_us);
                        let image = extract(&sample)?;
                        let arrived_us = if synced {
                            Some(clock_us(&pipeline)?)
                        } else {
                            None
                        };
                        Ok(QueuedItem {
                            time_us: pts_us,
                            arrived_us,
                            image,
                        })
                    })()
                    .map_err(|e| SourceError::Read {
                        reason: format!("{label}: {e}"),
                    })?;
                    drop(sample);
                    if !handle.push(item) {
                        return Ok(());
                    }
                }
                Ok(())
            }) {
                // Stop GStreamer before joining any already-spawned worker blocked in pull_sample.
                if let Err(stop_err) = workers.stop_and_join(|| capture.stop()) {
                    log::error!("{stop_err}");
                }
                return Err(err);
            }
        }

        Ok(Self {
            capture,
            workers,
            playout,
            origin_us: None,
            stopped: false,
        })
    }

    pub(super) fn next(
        &mut self,
        interrupted: &AtomicBool,
    ) -> Result<Option<CapturedPair<T>>, SourceError> {
        if self.stopped {
            return Ok(None);
        }
        let result = if self.playout.is_some() {
            self.next_synced(interrupted)
        } else {
            self.next_arrival_ordered(interrupted)
        };
        if !matches!(result, Ok(Some(_))) {
            let stopped = self.stop();
            if result.is_ok() {
                stopped?;
            } else if let Err(e) = stopped {
                log::error!("{e}");
            }
        }
        result
    }

    fn next_arrival_ordered(
        &mut self,
        interrupted: &AtomicBool,
    ) -> Result<Option<CapturedPair<T>>, SourceError> {
        let shared = self.workers.shared().clone();
        let mut state = shared.lock();
        loop {
            self.capture.check_error()?;
            GroupShared::check_errors(&state)?;
            if interrupted.load(Ordering::Relaxed) {
                return Ok(None);
            }
            if state
                .cameras
                .iter()
                .any(|c| c.queue.is_empty() && c.terminal.is_some())
            {
                return Ok(None);
            }
            if state.cameras.iter().all(|c| !c.queue.is_empty()) {
                let left = state.cameras[0].queue.pop_front().unwrap();
                let right = state.cameras[1].queue.pop_front().unwrap();
                shared.notify_producers();
                drop(state);
                let origin = *self.origin_us.get_or_insert(left.time_us);
                return Ok(Some(CapturedPair {
                    images: [left.image, right.image],
                    pts_us: left.time_us - origin,
                    capture: CaptureTiming {
                        times_us: vec![left.time_us, right.time_us],
                        at_us: left.time_us.max(right.time_us),
                        max_age_us: None,
                    },
                }));
            }
            state = shared.wait_consumer(state, Duration::from_millis(20));
        }
    }

    fn next_synced(
        &mut self,
        interrupted: &AtomicBool,
    ) -> Result<Option<CapturedPair<T>>, SourceError> {
        let shared = self.workers.shared().clone();
        let playout = self.playout.as_mut().unwrap();
        let mut resuming = true;
        let mut state = shared.lock();
        loop {
            self.capture.check_error()?;
            GroupShared::check_errors(&state)?;
            if interrupted.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let mut latest = None::<i64>;
            let mut popped = false;
            for (cam, slot) in state.cameras.iter_mut().enumerate() {
                for _ in 0..2 {
                    let Some(item) = slot.queue.pop_front() else {
                        break;
                    };
                    popped = true;
                    latest = Some(latest.map_or(item.time_us, |last| last.max(item.time_us)));
                    let arrived = item.arrived_us.ok_or_else(|| SourceError::Read {
                        reason: "missing capture receipt time".into(),
                    })?;
                    playout.push(cam, item.time_us, arrived, item.image)?;
                }
                if slot.queue.is_empty() && slot.terminal.is_some() {
                    playout.mark_ended(cam);
                }
            }
            if popped {
                shared.notify_producers();
            }
            if playout.is_drained() {
                return Ok(None);
            }
            let now = clock_us(&self.capture.pipeline)?;
            match playout.poll(now, &mut resuming, latest, 20_000)? {
                PollStep::Ready(batch) => {
                    drop(state);
                    let mut it = batch.captures.into_iter();
                    let (left, right) = (it.next().unwrap(), it.next().unwrap());
                    return Ok(Some(CapturedPair {
                        images: [left.image, right.image],
                        pts_us: batch.pts_us,
                        capture: batch.capture,
                    }));
                }
                PollStep::Wait(wait_us) => {
                    state = shared.wait_consumer(
                        state,
                        Duration::from_micros(wait_us.clamp(1, 20_000) as u64),
                    );
                }
            }
        }
    }

    pub(super) fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub(super) fn stop(&mut self) -> Result<(), SourceError> {
        self.stopped = true;
        self.playout = None;
        let capture = &self.capture;
        self.workers.stop_and_join(|| capture.stop())
    }

    #[cfg(test)]
    pub(super) fn test_app_sources(&self) -> [gstreamer_app::AppSrc; 2] {
        ["left", "right"].map(|label| {
            self.capture
                .pipeline
                .by_name(label)
                .unwrap()
                .downcast::<gst::Bin>()
                .unwrap()
                .by_name("source")
                .unwrap()
                .downcast::<gstreamer_app::AppSrc>()
                .unwrap()
        })
    }
}

impl<T: Send + 'static> Drop for CapturePair<T> {
    fn drop(&mut self) {
        self.stopped = true;
        self.playout = None;
        let capture = &self.capture;
        if let Err(e) = self.workers.stop_and_join(|| capture.stop()) {
            log::error!("{e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gstreamer_app::AppSrc;
    use std::sync::{Arc, mpsc};

    const IDLE: &str = "appsrc is-live=true ! appsink name=sink sync=false";
    const FINITE: &str = "videotestsrc num-buffers=2 ! video/x-raw,format=I420,width=64,height=32 ! appsink name=sink sync=false";
    const LIVE_APP: &str =
        "appsrc name=source is-live=true format=time ! appsink name=sink sync=false";

    fn push_pts(src: &AppSrc, time_us: u64, byte: u8) {
        let mut buf = gst::Buffer::from_mut_slice(vec![byte]);
        buf.get_mut()
            .unwrap()
            .set_pts(gst::ClockTime::from_useconds(time_us));
        src.push_buffer(buf).unwrap();
    }

    #[test]
    fn sample_time_clock_loss_timeline_reset_eos_and_cancellation() {
        gst::init().unwrap();
        let mut seg = gst::FormattedSegment::<gst::ClockTime>::new();
        seg.set_start(gst::ClockTime::from_seconds(5));
        seg.set_base(gst::ClockTime::from_seconds(2));
        let mut buf = gst::Buffer::new();
        buf.get_mut()
            .unwrap()
            .set_pts(gst::ClockTime::from_seconds(6));
        assert_eq!(
            sample_time_us(&gst::Sample::builder().buffer(&buf).segment(&seg).build()).unwrap(),
            3_000_000
        );
        buf.get_mut().unwrap().set_pts(None);
        assert!(
            sample_time_us(&gst::Sample::builder().buffer(&buf).segment(&seg).build()).is_err()
        );

        // Clock loss takes precedence over cancellation.
        let mut pair = CapturePair::start([IDLE; 2], |s| Ok(s.clone()), None).unwrap();
        let pipeline = pair.capture.pipeline.clone();
        pair.capture
            .bus
            .post(
                gst::message::ClockLost::builder(&pipeline.clock().unwrap())
                    .src(&pipeline)
                    .build(),
            )
            .unwrap();
        assert!(
            pair.next(&AtomicBool::new(true))
                .unwrap_err()
                .to_string()
                .contains("clock lost")
        );
        assert!(pair.is_stopped());

        // Finite drain -> EOS, and starved peer cancellation/error propagation.
        let mut pair = CapturePair::start([FINITE; 2], |s| Ok(s.clone()), None).unwrap();
        for _ in 0..2 {
            assert!(pair.next(&AtomicBool::new(false)).unwrap().is_some());
        }
        assert!(pair.next(&AtomicBool::new(false)).unwrap().is_none());
        assert!(pair.is_stopped());

        let mut pair = CapturePair::start([LIVE_APP; 2], |s| Ok(s.clone()), None).unwrap();
        let srcs = pair.test_app_sources();
        push_pts(&srcs[0], 5_000_000, 1);
        push_pts(&srcs[1], 5_000_000, 2);
        assert!(pair.next(&AtomicBool::new(false)).unwrap().is_some());
        push_pts(&srcs[0], 5_000_000, 3); // duplicate PTS with silent peer
        assert!(
            pair.next(&AtomicBool::new(false))
                .unwrap_err()
                .to_string()
                .contains("timeline reset")
        );

        let mut pair = CapturePair::start([IDLE, FINITE], |s| Ok(s.clone()), None).unwrap();
        let flag = Arc::new(AtomicBool::new(false));
        let f2 = flag.clone();
        let (tx, rx) = mpsc::channel();
        let t = std::thread::spawn(move || {
            let res = pair.next(&f2);
            drop(pair);
            tx.send(res).unwrap();
        });
        std::thread::sleep(Duration::from_millis(30));
        flag.store(true, Ordering::Relaxed);
        assert!(
            rx.recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap()
                .is_none()
        );
        t.join().unwrap();
    }

    #[test]
    fn synced_reuse_expiry_and_finite_buffer_pool_recycling() {
        type Mapped = Arc<gst::MappedBuffer<gst::buffer::Readable>>;
        let input = "appsrc name=source is-live=true format=time caps=video/x-raw,format=NV12,width=4,height=2,framerate=30/1 ! appsink name=sink sync=false";
        let mut pair = CapturePair::<Mapped>::start(
            [input; 2],
            |s| {
                s.buffer()
                    .unwrap()
                    .to_owned()
                    .into_mapped_buffer_readable()
                    .map(Arc::new)
                    .map_err(|_| SourceError::Read {
                        reason: "map failed".into(),
                    })
            },
            Some((
                Config {
                    wait_us: 20_000,
                    skew_us: 20_000,
                    max_age_us: 150_000,
                    capacity: 2,
                },
                30,
            )),
        )
        .unwrap();
        let sources = pair.test_app_sources();
        let pools: [gst::BufferPool; 2] = std::array::from_fn(|_| {
            let pool = gst::BufferPool::new();
            let mut cfg = pool.config();
            cfg.set_params(None, 12, 4, 4);
            pool.set_config(cfg).unwrap();
            pool.set_active(true).unwrap();
            pool
        });
        let acquire = |cam: usize| {
            let opts =
                gst::BufferPoolAcquireParams::with_flags(gst::BufferPoolAcquireFlags::DONTWAIT);
            pools[cam].acquire_buffer(Some(&opts)).ok()
        };
        let push_pool = |cam: usize, marker: u8, t: i64| {
            let mut buf = acquire(cam).expect("pool starved");
            let r = buf.get_mut().unwrap();
            r.set_pts(gst::ClockTime::from_useconds(t as u64));
            r.map_writable().unwrap().as_mut_slice().fill(marker);
            sources[cam].push_buffer(buf).unwrap();
        };

        let mut prev: Option<CapturedPair<Mapped>> = None;
        for idx in 0..8u8 {
            let t = clock_us(&pair.capture.pipeline).unwrap();
            for cam in 0..2 {
                if idx != 2 || cam != 1 {
                    push_pool(cam, idx, t);
                }
            }
            let frame = pair.next(&AtomicBool::new(false)).unwrap().unwrap();
            if idx == 2 {
                assert!(Arc::ptr_eq(
                    &frame.images[1],
                    &prev.as_ref().unwrap().images[1]
                ));
            }
            prev = Some(frame);
        }
        // Dropping source leaves downstream mapped buffer valid until released; then all 4 recycle.
        pair.stop().unwrap();
        assert!(
            prev.as_ref().unwrap().images[0]
                .as_slice()
                .iter()
                .all(|&b| b == 7)
        );
        drop(prev);
        for (cam, pool) in pools.iter().enumerate() {
            let held: Vec<_> = (0..4)
                .map(|_| acquire(cam).expect("leaked pool buffer"))
                .collect();
            assert!(acquire(cam).is_none());
            drop(held);
            pool.set_active(false).unwrap();
        }
    }
}
