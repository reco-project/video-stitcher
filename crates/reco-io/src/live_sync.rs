//! Unified live multi-camera synchronization and worker combinator.
//!
//! Combines:
//! - [`Selector`]: pure bounded multi-camera timestamp matching & reuse state machine
//! - Rational output slot cadence, resume/skip handling, and
//!   [`reco_core::source::CaptureTiming`] construction shared by RTSP and GStreamer
//! - Generic multi-camera worker lifecycle, queue policies, startup metadata barrier,
//!   error propagation, and cleanup scoping

use std::collections::VecDeque;
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
use std::time::Duration;
#[cfg(feature = "ffmpeg")]
use std::time::Instant;

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
use reco_core::source::{CaptureTiming, SourceError};

#[cfg(feature = "ffmpeg")]
use crate::decoder_cleanup::DecoderCleanup;
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
use crate::decoder_cleanup::DecoderTask;

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
fn read_error(reason: impl ToString) -> SourceError {
    SourceError::Read {
        reason: reason.to_string(),
    }
}

/// Explicit capture selection policy; no platform or cadence defaults are implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Latest arrival permitted for a slot, measured from its scheduled time.
    pub wait_us: i64,
    /// Maximum spread among captures considered together for replacement; also limits
    /// captures ahead of the scheduled slot.
    pub skew_us: i64,
    /// Maximum capture age at the selected set's media assessment time.
    pub max_age_us: i64,
    /// Pending images per input, excluding its one previously selected image.
    pub capacity: usize,
}

/// Invalid policy, timeline, or inability to produce an admissible complete set.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// Invalid dimensions or limits.
    Config,
    /// Missing ordering, negative time, inconsistent slot, or timestamp overflow.
    Clock,
    /// An input has never supplied an eligible image.
    Missing(usize),
    /// An input's previous image is too old.
    Expired(usize),
    /// No bounded-skew replacement or age-valid previous set is available.
    Skew,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config => write!(f, "invalid capture synchronization limits"),
            Self::Clock => write!(f, "capture synchronization clock or ordering is invalid"),
            Self::Missing(c) => write!(f, "camera {c} has no eligible initial image"),
            Self::Expired(c) => write!(f, "camera {c} image exceeded the reuse age limit"),
            Self::Skew => write!(f, "new camera images exceed the allowed capture skew"),
        }
    }
}

impl std::error::Error for Error {}

/// Original capture time and its retained immutable image handle.
#[derive(Clone, Debug)]
pub struct Capture<T> {
    /// Mapped source time, fixed for this capture's lifetime.
    pub time_us: i64,
    /// Caller-owned shared handle; selection never accesses pixel storage.
    pub image: T,
}

struct Queued<T> {
    capture: Capture<T>,
    arrived_us: i64,
}

/// One image per input, preserving original capture identity.
#[derive(Debug)]
pub struct Selection<T> {
    /// Media assessment time, also suitable for output PTS after origin adjustment.
    pub at_us: i64,
    /// Images in input order, including any held captures.
    pub captures: Vec<Capture<T>>,
}

/// Bounded pure state machine; the caller performs all waiting and I/O.
pub struct Selector<T> {
    config: Config,
    queues: Vec<VecDeque<Queued<T>>>,
    previous: Vec<Option<Capture<T>>>,
    received: Vec<Option<(i64, i64)>>,
    cursor: Vec<Option<usize>>,
    best: Vec<Option<usize>>,
    last_event: Option<i64>,
    emitted: Option<i64>,
    skipped_slot: Option<i64>,
    pending: Option<i64>,
}

impl<T> Selector<T> {
    /// Allocate bounded queues and reusable search scratch for a nonempty input set.
    pub fn new(inputs: usize, config: Config) -> Result<Self, Error> {
        if inputs == 0
            || config.capacity == 0
            || config.wait_us < 0
            || config.skew_us < 0
            || config.max_age_us < config.skew_us
        {
            return Err(Error::Config);
        }
        Ok(Self {
            config,
            queues: (0..inputs)
                .map(|_| VecDeque::with_capacity(config.capacity))
                .collect(),
            previous: (0..inputs).map(|_| None).collect(),
            received: vec![None; inputs],
            cursor: vec![None; inputs],
            best: vec![None; inputs],
            last_event: None,
            emitted: None,
            skipped_slot: None,
            pending: None,
        })
    }

    fn check_clock(&self, now_us: i64) -> Result<(), Error> {
        if now_us < 0 || self.last_event.is_some_and(|last| now_us < last) {
            Err(Error::Clock)
        } else {
            Ok(())
        }
    }

    /// Push one decoded image on the common source clock.
    pub fn push(
        &mut self,
        camera: usize,
        capture: Capture<T>,
        arrived_us: i64,
    ) -> Result<(), Error> {
        if camera >= self.queues.len()
            || capture.time_us < 0
            || capture.time_us > arrived_us
            || self.received[camera]
                .is_some_and(|(last, arrival)| capture.time_us <= last || arrived_us < arrival)
        {
            return Err(Error::Clock);
        }
        self.received[camera] = Some((capture.time_us, arrived_us));
        let queue = &mut self.queues[camera];
        if queue.len() == self.config.capacity {
            queue.pop_front();
        }
        queue.push_back(Queued {
            capture,
            arrived_us,
        });
        Ok(())
    }

    /// Select the compatible set with least total distance from `slot_us` (preferring later
    /// captures on ties), or return `Ok(None)` if waiting before the deadline.
    pub fn poll(&mut self, slot_us: i64, now_us: i64) -> Result<Option<Selection<T>>, Error>
    where
        T: Clone,
    {
        self.check_clock(now_us)?;
        if slot_us < 0
            || self.emitted.is_some_and(|last| slot_us <= last)
            || self.skipped_slot.is_some_and(|last| slot_us <= last)
            || self.pending.is_some_and(|pending| pending != slot_us)
        {
            return Err(Error::Clock);
        }
        let deadline = slot_us
            .checked_add(self.config.wait_us)
            .ok_or(Error::Clock)?;
        let upper = slot_us
            .checked_add(self.config.skew_us)
            .ok_or(Error::Clock)?;
        self.last_event = Some(now_us);
        self.pending = Some(slot_us);
        let lower = slot_us.saturating_sub(self.config.max_age_us);
        for (queue, previous) in self.queues.iter_mut().zip(&mut self.previous) {
            while queue.front().is_some_and(|f| f.capture.time_us < lower) {
                queue.pop_front();
            }
            // Release unusable owners before waiting so finite pools can capture replacements.
            if previous.as_ref().is_some_and(|f| f.time_us < lower) {
                *previous = None;
            }
        }
        if now_us < slot_us {
            return Ok(None);
        }
        self.best.fill(None);
        let eligible = |q: &Queued<T>| {
            q.capture.time_us <= upper && q.arrived_us <= now_us && q.arrived_us <= deadline
        };
        let mut active = 0;
        for (cam, (cursor, queue)) in self.cursor.iter_mut().zip(&self.queues).enumerate() {
            *cursor = queue
                .front()
                .filter(|f| eligible(f))
                .map(|_| usize::from(self.previous[cam].is_none()));
            active += usize::from(cursor.is_some());
        }
        let unavailable = |cam| {
            if self.emitted.is_some() {
                Error::Expired(cam)
            } else {
                Error::Missing(cam)
            }
        };
        if active != self.queues.len() {
            if now_us < deadline {
                return Ok(None);
            }
            for (cam, cursor) in self.cursor.iter().enumerate() {
                if cursor.is_none() && self.previous[cam].is_none() {
                    return Err(unavailable(cam));
                }
            }
        }
        let candidate = |cam: usize, cursor: usize| {
            if cursor == 0 {
                self.previous[cam].as_ref()
            } else {
                self.queues[cam]
                    .get(cursor - 1)
                    .filter(|f| eligible(f))
                    .map(|f| &f.capture)
            }
        };
        let mut best_distance = None;
        if active > 0 {
            loop {
                let (mut earliest, mut min, mut max, mut complete) = (0, i64::MAX, 0, true);
                for cam in 0..self.queues.len() {
                    let Some(c) = self.cursor[cam] else {
                        continue;
                    };
                    let Some(frame) = candidate(cam, c) else {
                        complete = false;
                        break;
                    };
                    if frame.time_us < min {
                        min = frame.time_us;
                        earliest = cam;
                    }
                    max = max.max(frame.time_us);
                }
                if !complete {
                    break;
                }
                if max - min <= self.config.skew_us {
                    let window_end = min.saturating_add(self.config.skew_us);
                    let (mut distance, mut advanced) = (0u128, false);
                    for (cam, cursor) in self.cursor.iter_mut().enumerate() {
                        let Some(c) = cursor else {
                            continue;
                        };
                        let mut time = candidate(cam, *c).unwrap().time_us;
                        while let Some(next) = candidate(cam, *c + 1) {
                            if next.time_us > window_end
                                || next.time_us.abs_diff(slot_us) > time.abs_diff(slot_us)
                            {
                                break;
                            }
                            *c += 1;
                            advanced = true;
                            time = next.time_us;
                        }
                        distance += u128::from(time.abs_diff(slot_us));
                    }
                    if best_distance.is_none_or(|best| distance <= best) {
                        best_distance = Some(distance);
                        self.best.clone_from(&self.cursor);
                    }
                    if advanced {
                        continue;
                    }
                }
                *self.cursor[earliest].as_mut().unwrap() += 1;
            }
        }
        if best_distance.is_none() && active > 0 {
            if now_us < deadline {
                return Ok(None);
            }
            if self.previous.iter().any(Option::is_none) {
                return Err(Error::Skew);
            }
        }
        if now_us < deadline && self.best.iter().any(|s| s.is_none_or(|i| i == 0)) {
            return Ok(None);
        }
        let at_us = self
            .best
            .iter()
            .enumerate()
            .filter_map(|(cam, sel)| {
                sel.filter(|&i| i > 0)
                    .map(|i| self.queues[cam][i - 1].capture.time_us)
            })
            .fold(slot_us, i64::max);
        for (cam, sel) in self.best.iter().enumerate() {
            let frame = match sel {
                Some(i) if *i > 0 => &self.queues[cam][*i - 1].capture,
                _ => self.previous[cam]
                    .as_ref()
                    .ok_or_else(|| unavailable(cam))?,
            };
            if at_us - frame.time_us > self.config.max_age_us {
                return Err(Error::Expired(cam));
            }
        }
        for (cam, sel) in self.best.iter().enumerate() {
            if let Some(index) = sel.filter(|&i| i > 0) {
                for _ in 1..index {
                    self.queues[cam].pop_front();
                }
                self.previous[cam] = self.queues[cam].pop_front().map(|f| f.capture);
            }
        }
        self.emitted = Some(at_us);
        self.pending = None;
        Ok(Some(Selection {
            at_us,
            captures: self
                .previous
                .iter()
                .map(|c| c.as_ref().unwrap().clone())
                .collect(),
        }))
    }

    /// Abandon a pending slot after its deadline while retaining queued future captures.
    pub fn skip_pending(&mut self) -> Result<(), Error> {
        let slot = self.pending.ok_or(Error::Clock)?;
        let deadline = slot.checked_add(self.config.wait_us).ok_or(Error::Clock)?;
        if self.last_event.is_none_or(|now| now < deadline) {
            return Err(Error::Clock);
        }
        for previous in &mut self.previous {
            *previous = None;
        }
        for queue in &mut self.queues {
            while queue.front().is_some_and(|f| f.capture.time_us < slot) {
                queue.pop_front();
            }
        }
        self.skipped_slot = Some(slot);
        self.pending = None;
        Ok(())
    }

    /// Whether an input still has unselected images queued.
    pub fn has_pending(&self, camera: usize) -> bool {
        self.queues.get(camera).is_some_and(|q| !q.is_empty())
    }
}

/// Rational slot cadence preserving fractional microsecond phase without rounding drift.
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) struct SlotCadence {
    fps: (u32, u32),
    slot: Option<i64>,
    remainder: u64,
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
impl SlotCadence {
    pub(crate) fn new(fps: (u32, u32)) -> Result<Self, SourceError> {
        if fps.0 == 0 || fps.1 == 0 || u64::from(fps.0) > 1_000_000 * u64::from(fps.1) {
            return Err(SourceError::Init {
                path: "live synchronization".into(),
                reason: "capture cadence must be positive and <= 1000000 fps".into(),
            });
        }
        Ok(Self {
            fps,
            slot: None,
            remainder: 0,
        })
    }

    pub(crate) fn slot(&self) -> Option<i64> {
        self.slot
    }

    pub(crate) fn init(&mut self, slot: i64) {
        if self.slot.is_none() {
            self.slot = Some(slot);
        }
    }

    /// Advance the slot strictly past `after_us` while preserving rational phase.
    pub(crate) fn advance(&mut self, after_us: i64) -> Result<i64, SourceError> {
        let slot = self.slot.expect("cadence slot initialized");
        let distance = u128::try_from(i128::from(after_us) - i128::from(slot))
            .map_err(|_| read_error("live cadence cannot move backwards"))?;
        let scale = 1_000_000u128 * u128::from(self.fps.1);
        let rate = u128::from(self.fps.0);
        let ticks = ((distance + 1) * rate - u128::from(self.remainder)).div_ceil(scale);
        let numerator = ticks * scale + u128::from(self.remainder);
        let step =
            i64::try_from(numerator / rate).map_err(|_| read_error("live cadence overflow"))?;
        let next = slot
            .checked_add(step)
            .ok_or_else(|| read_error("live cadence overflow"))?;
        self.slot = Some(next);
        self.remainder = (numerator % rate) as u64;
        Ok(next)
    }
}

/// Output of one synchronized playout slot.
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) struct SyncedBatch<T> {
    pub(crate) captures: Vec<Capture<T>>,
    pub(crate) pts_us: i64,
    #[cfg(feature = "ffmpeg")]
    pub(crate) origin_us: i64,
    pub(crate) capture: CaptureTiming,
}

/// Result of polling [`PlayoutSync`].
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) enum PollStep<T> {
    Ready(SyncedBatch<T>),
    Wait(i64),
}

/// Shared synchronized playout driver combining [`Selector`], [`SlotCadence`],
/// interactive pause/resume slot skipping, and [`CaptureTiming`] construction.
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) struct PlayoutSync<T> {
    selector: Selector<T>,
    cadence: SlotCadence,
    config: Config,
    waiting: bool,
    output_origin_us: Option<i64>,
    ended: Vec<bool>,
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
impl<T> PlayoutSync<T> {
    pub(crate) fn new(inputs: usize, config: Config, fps: (u32, u32)) -> Result<Self, SourceError> {
        let cadence = SlotCadence::new(fps)?;
        let selector = Selector::new(inputs, config).map_err(|e| SourceError::Init {
            path: "live synchronization".into(),
            reason: e.to_string(),
        })?;
        Ok(Self {
            selector,
            cadence,
            config,
            waiting: false,
            output_origin_us: None,
            ended: vec![false; inputs],
        })
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn is_uninitialized(&self) -> bool {
        self.cadence.slot().is_none()
    }

    #[cfg(all(test, feature = "ffmpeg"))]
    pub(crate) fn output_origin_us(&self) -> Option<i64> {
        self.output_origin_us
    }

    pub(crate) fn push(
        &mut self,
        camera: usize,
        time_us: i64,
        arrived_us: i64,
        image: T,
    ) -> Result<(), SourceError> {
        self.selector
            .push(camera, Capture { time_us, image }, arrived_us)
            .map_err(read_error)
    }

    pub(crate) fn mark_ended(&mut self, camera: usize) {
        if let Some(flag) = self.ended.get_mut(camera) {
            *flag = true;
        }
    }

    pub(crate) fn is_drained(&self) -> bool {
        self.ended
            .iter()
            .enumerate()
            .any(|(cam, ended)| *ended && !self.selector.has_pending(cam))
    }

    pub(crate) fn poll(
        &mut self,
        now_us: i64,
        resuming: &mut bool,
        init_slot: Option<i64>,
        default_wait_us: i64,
    ) -> Result<PollStep<T>, SourceError>
    where
        T: Clone,
    {
        if let Some(initial) = init_slot {
            self.cadence.init(initial);
        }
        let Some(mut slot) = self.cadence.slot() else {
            return Ok(PollStep::Wait(default_wait_us));
        };
        if *resuming || !self.waiting {
            if now_us.saturating_sub(slot) > self.config.wait_us {
                if self.waiting {
                    match self.selector.poll(slot, now_us) {
                        Ok(Some(_)) => {}
                        Err(Error::Clock | Error::Config) => {
                            return Err(read_error("live selector clock changed"));
                        }
                        _ => self.selector.skip_pending().map_err(read_error)?,
                    }
                }
                slot = self.cadence.advance(now_us - 1)?;
            }
            self.waiting = true;
            *resuming = false;
        }
        match self.selector.poll(slot, now_us).map_err(read_error)? {
            Some(selection) => {
                self.waiting = false;
                self.cadence.advance(selection.at_us)?;
                let origin_us = *self.output_origin_us.get_or_insert(selection.at_us);
                let times_us = selection.captures.iter().map(|c| c.time_us).collect();
                Ok(PollStep::Ready(SyncedBatch {
                    captures: selection.captures,
                    pts_us: selection.at_us - origin_us,
                    #[cfg(feature = "ffmpeg")]
                    origin_us,
                    capture: CaptureTiming {
                        at_us: selection.at_us,
                        times_us,
                        max_age_us: Some(self.config.max_age_us as u64),
                    },
                }))
            }
            None => {
                let deadline = slot
                    .checked_add(self.config.wait_us)
                    .ok_or_else(|| read_error("live slot deadline overflow"))?;
                Ok(PollStep::Wait(if now_us < slot {
                    slot - now_us
                } else {
                    deadline - now_us
                }))
            }
        }
    }
}

/// Queue overflow behavior for [`WorkerGroup`] producers.
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum QueueMode {
    /// Evict oldest unread item when full (used by RTSP TCP workers).
    #[cfg(feature = "ffmpeg")]
    DropOldest(usize),
    /// Block producer until consumer drains or group closes (used by GStreamer workers).
    #[cfg(feature = "gstreamer")]
    Backpressure(usize),
}

/// One timestamped frame delivered by a [`WorkerGroup`] camera thread.
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) struct QueuedItem<T> {
    pub(crate) time_us: i64,
    pub(crate) arrived_us: Option<i64>,
    pub(crate) image: T,
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) struct CameraSlot<T, M> {
    #[cfg(feature = "ffmpeg")]
    pub(crate) meta: Option<M>,
    #[cfg(not(feature = "ffmpeg"))]
    _meta: std::marker::PhantomData<M>,
    pub(crate) queue: VecDeque<QueuedItem<T>>,
    pub(crate) terminal: Option<Result<(), SourceError>>,
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
impl<T, M> Default for CameraSlot<T, M> {
    fn default() -> Self {
        Self {
            #[cfg(feature = "ffmpeg")]
            meta: None,
            #[cfg(not(feature = "ffmpeg"))]
            _meta: std::marker::PhantomData,
            queue: VecDeque::new(),
            terminal: None,
        }
    }
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) struct GroupState<T, M> {
    pub(crate) cameras: Vec<CameraSlot<T, M>>,
    pub(crate) closed: bool,
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) struct GroupShared<T, M> {
    mode: QueueMode,
    state: Mutex<GroupState<T, M>>,
    wake_consumer: Condvar,
    wake_producers: Condvar,
    stop: AtomicBool,
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
impl<T, M> GroupShared<T, M> {
    pub(crate) fn lock(&self) -> MutexGuard<'_, GroupState<T, M>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    pub(crate) fn signal_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        let mut state = self.lock();
        state.closed = true;
        for cam in &mut state.cameras {
            cam.queue.clear();
        }
        self.wake_producers.notify_all();
        self.wake_consumer.notify_all();
    }

    pub(crate) fn check_errors(state: &GroupState<T, M>) -> Result<(), SourceError> {
        for cam in &state.cameras {
            if let Some(Err(error)) = &cam.terminal {
                return Err(error.clone());
            }
        }
        Ok(())
    }

    pub(crate) fn wait_consumer<'a>(
        &self,
        guard: MutexGuard<'a, GroupState<T, M>>,
        timeout: Duration,
    ) -> MutexGuard<'a, GroupState<T, M>> {
        self.wake_consumer
            .wait_timeout(guard, timeout)
            .unwrap_or_else(|e| e.into_inner())
            .0
    }

    #[cfg(feature = "gstreamer")]
    pub(crate) fn notify_producers(&self) {
        self.wake_producers.notify_all();
    }
}

/// Producer-side handle passed into each [`WorkerGroup`] thread.
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) struct WorkerHandle<T, M = ()> {
    camera: usize,
    shared: Arc<GroupShared<T, M>>,
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
impl<T, M> WorkerHandle<T, M> {
    #[cfg(feature = "ffmpeg")]
    pub(crate) fn shared(&self) -> &Arc<GroupShared<T, M>> {
        &self.shared
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn is_stopped(&self) -> bool {
        self.shared.is_stopped()
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn set_metadata_and_push(&self, meta: M, item: QueuedItem<T>) -> bool {
        let mut state = self.shared.lock();
        if state.closed {
            return false;
        }
        let cam = &mut state.cameras[self.camera];
        cam.meta.get_or_insert(meta);
        match self.shared.mode {
            QueueMode::DropOldest(cap) => {
                if cam.queue.len() == cap {
                    cam.queue.pop_front();
                }
                cam.queue.push_back(item);
            }
            #[cfg(feature = "gstreamer")]
            QueueMode::Backpressure(cap) => {
                while !state.closed && state.cameras[self.camera].queue.len() >= cap {
                    state = self
                        .shared
                        .wake_producers
                        .wait(state)
                        .unwrap_or_else(|e| e.into_inner());
                }
                if state.closed {
                    return false;
                }
                state.cameras[self.camera].queue.push_back(item);
            }
        }
        self.shared.wake_consumer.notify_one();
        true
    }

    #[cfg(feature = "gstreamer")]
    pub(crate) fn push(&self, item: QueuedItem<T>) -> bool {
        let mut state = self.shared.lock();
        match self.shared.mode {
            QueueMode::Backpressure(cap) => {
                while !state.closed && state.cameras[self.camera].queue.len() >= cap {
                    state = self
                        .shared
                        .wake_producers
                        .wait(state)
                        .unwrap_or_else(|e| e.into_inner());
                }
                if state.closed {
                    return false;
                }
                state.cameras[self.camera].queue.push_back(item);
            }
            #[cfg(feature = "ffmpeg")]
            QueueMode::DropOldest(cap) => {
                if state.closed {
                    return false;
                }
                let q = &mut state.cameras[self.camera].queue;
                if q.len() == cap {
                    q.pop_front();
                }
                q.push_back(item);
            }
        }
        self.shared.wake_consumer.notify_one();
        true
    }
}

/// Generic multi-camera worker group with unified cancellation, queuing, and teardown.
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
pub(crate) struct WorkerGroup<T, M = ()> {
    shared: Arc<GroupShared<T, M>>,
    workers: Vec<DecoderTask>,
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
impl<T: Send + 'static, M: Send + 'static> WorkerGroup<T, M> {
    pub(crate) fn new(cameras: usize, mode: QueueMode) -> Self {
        #[allow(clippy::infallible_destructuring_match)]
        let cap = match mode {
            #[cfg(feature = "ffmpeg")]
            QueueMode::DropOldest(cap) => cap,
            #[cfg(feature = "gstreamer")]
            QueueMode::Backpressure(cap) => cap,
        };
        assert!(cap > 0, "WorkerGroup queue capacity must be non-zero");
        Self {
            shared: Arc::new(GroupShared {
                mode,
                state: Mutex::new(GroupState {
                    cameras: (0..cameras).map(|_| CameraSlot::default()).collect(),
                    closed: false,
                }),
                wake_consumer: Condvar::new(),
                wake_producers: Condvar::new(),
                stop: AtomicBool::new(false),
            }),
            workers: Vec::with_capacity(cameras),
        }
    }

    pub(crate) fn shared(&self) -> &Arc<GroupShared<T, M>> {
        &self.shared
    }

    pub(crate) fn spawn(
        &mut self,
        camera: usize,
        thread_name: String,
        init_path: &str,
        f: impl FnOnce(WorkerHandle<T, M>) -> Result<(), SourceError> + Send + 'static,
    ) -> Result<(), SourceError> {
        let shared = self.shared.clone();
        let panic_name = thread_name.clone();
        let worker = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let handle = WorkerHandle {
                    camera,
                    shared: shared.clone(),
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(handle)))
                    .unwrap_or_else(|_| Err(read_error(format!("{panic_name} worker panicked"))));
                shared.lock().cameras[camera].terminal = Some(result);
                shared.wake_consumer.notify_one();
            })
            .map_err(|e| SourceError::Init {
                path: init_path.into(),
                reason: format!("cannot start worker: {e}"),
            })?;
        self.workers.push(DecoderTask::new(worker));
        Ok(())
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn wait_metadata(
        &self,
        start: Instant,
        timeout: Duration,
        interrupted: &AtomicBool,
        label: &str,
    ) -> Result<Vec<M>, SourceError>
    where
        M: Copy,
    {
        let invalid = |reason: &str| SourceError::Init {
            path: label.into(),
            reason: reason.into(),
        };
        let mut state = self.shared.lock();
        loop {
            GroupShared::check_errors(&state)?;
            if interrupted.load(Ordering::Relaxed) {
                return Err(invalid("RTSP opening cancelled"));
            }
            if start.elapsed() >= timeout {
                return Err(invalid("RTSP initial image deadline exceeded"));
            }
            if state.cameras.iter().all(|c| c.meta.is_some()) {
                return Ok(state.cameras.iter().map(|c| c.meta.unwrap()).collect());
            }
            if state
                .cameras
                .iter()
                .any(|c| c.terminal.is_some() && c.meta.is_none())
            {
                return Err(invalid("RTSP input ended before its initial image"));
            }
            state = self.shared.wait_consumer(state, Duration::from_millis(10));
        }
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn defer_cleanup(&mut self, cleanup: &DecoderCleanup) {
        for worker in &mut self.workers {
            worker.defer_to(cleanup);
        }
    }

    #[cfg(all(test, feature = "ffmpeg"))]
    pub(crate) fn push_test_task(&mut self, task: DecoderTask) {
        self.workers.push(task);
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn signal_stop(&self) {
        self.shared.signal_stop();
    }

    #[cfg(feature = "gstreamer")]
    pub(crate) fn stop_and_join(
        &mut self,
        before_join: impl FnOnce() -> Result<(), SourceError>,
    ) -> Result<(), SourceError> {
        self.shared.signal_stop();
        let mut res = before_join();
        for mut worker in self.workers.drain(..) {
            if worker.join_now().is_err() && res.is_ok() {
                res = Err(read_error("capture worker panicked"));
            }
        }
        res
    }
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
impl<T, M> Drop for WorkerGroup<T, M> {
    fn drop(&mut self) {
        // Disconnect queues and wake all workers before DecoderTask fields drop & join.
        self.shared.signal_stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn cfg() -> Config {
        Config {
            wait_us: 20_000,
            skew_us: 10_000,
            max_age_us: 50_000,
            capacity: 4,
        }
    }

    fn push(s: &mut Selector<Arc<i64>>, cam: usize, t: i64, arr: i64) {
        s.push(
            cam,
            Capture {
                time_us: t,
                image: Arc::new(t),
            },
            arr,
        )
        .unwrap();
    }

    fn times(set: &Selection<Arc<i64>>) -> Vec<i64> {
        set.captures.iter().map(|c| c.time_us).collect()
    }

    #[test]
    fn config_clock_ordering_and_skip_pending_contracts() {
        for bad in [
            (0, cfg()),
            (
                2,
                Config {
                    capacity: 0,
                    ..cfg()
                },
            ),
            (
                2,
                Config {
                    wait_us: -1,
                    ..cfg()
                },
            ),
            (
                2,
                Config {
                    skew_us: -1,
                    ..cfg()
                },
            ),
            (
                2,
                Config {
                    max_age_us: 9_999,
                    ..cfg()
                },
            ),
        ] {
            assert_eq!(Selector::<()>::new(bad.0, bad.1).err(), Some(Error::Config));
        }

        let mut s = Selector::<()>::new(2, cfg()).unwrap();
        assert_eq!(s.poll(0, 20_000).unwrap_err(), Error::Missing(0));
        assert_eq!(s.skip_pending(), Ok(()));
        assert_eq!(s.poll(0, 20_000).unwrap_err(), Error::Clock);

        // Future captures survive skip_pending while retained/obsolete owners are released.
        let mut s = Selector::new(2, cfg()).unwrap();
        let old = Arc::new(0i64);
        let weak_old = Arc::downgrade(&old);
        s.push(
            0,
            Capture {
                time_us: 0,
                image: old,
            },
            0,
        )
        .unwrap();
        push(&mut s, 1, 0, 0);
        drop(s.poll(0, 0).unwrap().unwrap());
        push(&mut s, 0, 100_000, 100_000);
        push(&mut s, 1, 100_000, 100_000);
        assert_eq!(s.poll(60_000, 80_000).unwrap_err(), Error::Expired(0));
        s.skip_pending().unwrap();
        assert!(weak_old.upgrade().is_none());
        let resumed = s.poll(100_000, 100_000).unwrap().unwrap();
        assert_eq!(times(&resumed), vec![100_000, 100_000]);
    }

    #[test]
    fn selection_tiebreak_reuse_skew_and_expiry_invariants() {
        // Equal distance prefers later set; joint search beats independent nearest.
        let mut s = Selector::new(2, cfg()).unwrap();
        push(&mut s, 0, 95_000, 95_000);
        push(&mut s, 0, 105_000, 105_000);
        push(&mut s, 1, 95_000, 95_000);
        push(&mut s, 1, 105_000, 105_000);
        assert_eq!(
            times(&s.poll(100_000, 105_000).unwrap().unwrap()),
            vec![105_000, 105_000]
        );

        // Held capture retains Arc owner and expires cleanly past max_age_us.
        let mut s = Selector::new(2, cfg()).unwrap();
        push(&mut s, 0, 0, 0);
        push(&mut s, 1, 0, 0);
        let first = s.poll(0, 0).unwrap().unwrap();
        push(&mut s, 0, 30_000, 30_000);
        assert!(s.poll(30_000, 49_999).unwrap().is_none());
        let held = s.poll(30_000, 50_000).unwrap().unwrap();
        assert!(Arc::ptr_eq(
            &first.captures[1].image,
            &held.captures[1].image
        ));
        assert_eq!(times(&held), vec![30_000, 0]);
        assert_eq!(s.poll(60_000, 80_000).unwrap_err(), Error::Expired(1));

        // Incompatible new captures hold an age-valid previous set without relaxing skew.
        let mut s = Selector::new(2, cfg()).unwrap();
        push(&mut s, 0, 0, 0);
        push(&mut s, 1, 0, 0);
        let base = s.poll(0, 0).unwrap().unwrap();
        push(&mut s, 0, 15_000, 15_000);
        push(&mut s, 1, 35_000, 35_000);
        let kept = s.poll(30_000, 50_000).unwrap().unwrap();
        assert_eq!(times(&kept), times(&base));

        // Initial incompatible captures error with Skew at deadline.
        let mut s = Selector::new(2, cfg()).unwrap();
        push(&mut s, 0, 10_000, 10_000);
        push(&mut s, 1, 35_000, 35_000);
        assert_eq!(s.poll(30_000, 50_000).unwrap_err(), Error::Skew);
    }

    #[test]
    fn sweep_matches_exhaustive_oracle_across_input_counts() {
        fn brute(queues: &[Vec<i64>], slot: i64, skew: i64) -> Option<Vec<i64>> {
            fn dfs(
                queues: &[Vec<i64>],
                slot: i64,
                skew: i64,
                cur: &mut Vec<i64>,
                best: &mut Option<(u128, Vec<i64>)>,
            ) {
                if cur.len() == queues.len() {
                    let min = *cur.iter().min().unwrap();
                    let max = *cur.iter().max().unwrap();
                    if max - min <= skew {
                        let d: u128 = cur.iter().map(|&t| u128::from(t.abs_diff(slot))).sum();
                        if best.as_ref().is_none_or(|(bd, _)| d <= *bd) {
                            *best = Some((d, cur.clone()));
                        }
                    }
                    return;
                }
                for &t in &queues[cur.len()] {
                    cur.push(t);
                    dfs(queues, slot, skew, cur, best);
                    cur.pop();
                }
            }
            let mut best = None;
            dfs(queues, slot, skew, &mut Vec::new(), &mut best);
            best.map(|(_, v)| v)
        }

        let mut seed = 0x51a7_cafe_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed
        };
        for inputs in 1..=4 {
            for _ in 0..40 {
                let skew = (next() % 12 + 1) as i64;
                let slot = 100;
                let queues: Vec<Vec<i64>> = (0..inputs)
                    .map(|_| {
                        let mut q = Vec::new();
                        let mut t = 80;
                        for _ in 0..4 {
                            t += (next() % 10 + 1) as i64;
                            if t <= slot + skew {
                                q.push(t);
                            }
                        }
                        if q.is_empty() {
                            q.push(slot);
                        }
                        q
                    })
                    .collect();
                let mut s = Selector::new(
                    inputs,
                    Config {
                        wait_us: skew,
                        skew_us: skew,
                        max_age_us: 100,
                        capacity: 8,
                    },
                )
                .unwrap();
                for (cam, q) in queues.iter().enumerate() {
                    for &t in q {
                        s.push(
                            cam,
                            Capture {
                                time_us: t,
                                image: t,
                            },
                            t,
                        )
                        .unwrap();
                    }
                }
                let actual = s
                    .poll(slot, slot + skew)
                    .ok()
                    .flatten()
                    .map(|sel| sel.captures.into_iter().map(|c| c.time_us).collect());
                assert_eq!(actual, brute(&queues, slot, skew));
            }
        }
    }

    #[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
    #[test]
    fn rational_slot_cadence_preserves_phase_and_rejects_overflow() {
        let mut c = SlotCadence::new((30_000, 1001)).unwrap();
        c.init(0);
        for _ in 0..30 {
            let s = c.slot().unwrap();
            c.advance(s).unwrap();
        }
        assert_eq!(c.slot(), Some(1_001_000));
        assert_eq!(c.advance(1_070_000).unwrap(), 1_101_100);
        assert!(c.advance(i64::MAX).is_err());

        let mut c30 = SlotCadence::new((30, 1)).unwrap();
        c30.init(0);
        for _ in 0..30 {
            let s = c30.slot().unwrap();
            c30.advance(s).unwrap();
        }
        assert_eq!(c30.slot(), Some(1_000_000));
        assert_eq!(c30.advance(1_070_000).unwrap(), 1_100_000);
    }
}
