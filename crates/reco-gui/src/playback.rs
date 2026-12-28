//! Video playback controller.
//!
//! File timing and seeking, or non-blocking live frame selection.

use std::time::{Duration, Instant};

use reco_core::calibration::FrameSync;
use reco_core::gpu::GpuContext;
use reco_core::session::{PreviewFrame, Session, SessionError};
use reco_core::source::{FrameSet, FrameSource, SourceError, SourceFrame, SourceInfo};
use reco_io::{FileInput, OpenedSource, SourceOpenOptions, SourceSpec};

/// Playback state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayState {
    /// No source loaded.
    Empty,
    /// Paused on a frame.
    Paused,
    /// Playing at source FPS.
    Playing,
    /// Reached end of file.
    Finished,
}

/// Poll interval ONLY while an async seek frame is actively decoding.
const SEEK_POLL_INTERVAL: Duration = Duration::from_millis(8);

struct PendingSeek {
    target: u64,
    ready: Option<FrameSet>,
    next_poll_at: Instant,
}

/// Controls video file playback for the GUI.
///
/// Uses drift-free scheduling: frame advance timing is computed from a
/// wall-clock anchor set when playback starts, not from the last
/// successful advance. This prevents the cumulative lag that comes
/// from snapping the anchor to actual advance times (which are always
/// slightly late relative to the ideal frame boundary).
pub struct Playback {
    /// Release selected images and any pending lease before cancelling the source.
    decoded: Option<FrameSet>,
    preview: Option<(PreviewFrame, u64)>,
    pending_seek: Option<PendingSeek>,
    source: Option<OpenedSource>,
    info: Option<SourceInfo>,
    state: PlayState,
    frame_index: u64,
    total_frames: Option<u64>,
    frame_duration: Duration,
    /// Wall-clock time when playback started (or resumed) and the
    /// frame index at that moment. Used to compute the ideal target
    /// frame index without drift.
    playback_anchor: Option<(Instant, u64)>,
    /// Short backoff deadline used when the decoder channel is temporarily empty
    /// or between live RTSP frame polls so event-driven wakeups never busy-spin.
    decode_backoff_until: Option<Instant>,
}

impl Playback {
    pub fn color_metadata(&self) -> reco_io::ffmpeg::ColorMetadata {
        self.source
            .as_ref()
            .map_or_else(Default::default, OpenedSource::color_metadata)
    }

    /// Create an empty playback controller (no source loaded).
    pub fn new() -> Self {
        Self {
            source: None,
            info: None,
            state: PlayState::Empty,
            decoded: None,
            preview: None,
            frame_index: 0,
            pending_seek: None,
            total_frames: None,
            frame_duration: Duration::from_millis(33), // ~30fps default
            playback_anchor: None,
            decode_backoff_until: None,
        }
    }

    /// Open the calibrated camera inputs.
    ///
    /// Takes [`FileInput`] so multi-segment (concat) inputs span every file
    /// in the timeline - total frames, seeking, and the duration range cover
    /// the whole chain, not just the first segment.
    /// Selects native delivery when the display device and inputs support it.
    pub fn open(
        &mut self,
        inputs: &[FileInput],
        gpu: Option<&GpuContext>,
        sync: FrameSync,
        cleanup: &reco_io::DecoderCleanup,
    ) -> Result<(), SourceError> {
        let spec = SourceSpec::files(inputs.iter().cloned())
            .and_then(|spec| spec.with_frame_sync(sync))
            .map_err(|err| SourceError::Init {
                path: inputs
                    .first()
                    .map_or_else(String::new, |i| i.first().display().to_string()),
                reason: err.to_string(),
            })?;
        let mut options = SourceOpenOptions::interactive().with_cleanup(cleanup);
        if let Some(gpu) = gpu {
            options = options.with_gpu(gpu);
        }
        let source = spec.open(options)?;
        let info = source.info();
        let fps = info.fps;
        if info.fps_rational.is_none() {
            return Err(SourceError::Init {
                path: inputs[0].first().display().to_string(),
                reason: "video frame rate is unknown; timed playback is unavailable".into(),
            });
        }
        let mut candidate = Self::new();
        candidate.total_frames = source.total_frames();
        candidate.frame_duration = Duration::from_secs_f64(1.0 / fps);
        candidate.info = Some(info);
        candidate.source = Some(source);
        candidate.state = PlayState::Paused;

        // Keep the working source until the replacement can display a frame.
        if !candidate.advance_blocking()? {
            return Err(SourceError::Read {
                reason: "no frames available at the requested sync offset".into(),
            });
        }
        candidate.preview = self.preview.take();
        *self = candidate;
        Ok(())
    }

    /// Adopt an opened live source and its first selected image without waiting on network I/O.
    pub fn from_live(
        mut source: OpenedSource,
        first: SourceFrame,
        cleanup: &reco_io::DecoderCleanup,
    ) -> Self {
        source.defer_cleanup(cleanup);
        let info = source.info();
        let frame_duration = if info.fps.is_finite() && info.fps > 0.0 {
            Duration::from_secs_f64(1.0 / info.fps)
        } else {
            Duration::from_millis(33)
        };
        Self {
            info: Some(info),
            source: Some(source),
            state: PlayState::Playing,
            decoded: Some(first.images),
            frame_index: 1,
            frame_duration,
            ..Self::new()
        }
    }

    /// Whether selection follows a live source clock instead of a seekable file timeline.
    pub fn is_live(&self) -> bool {
        self.source.as_ref().is_some_and(OpenedSource::is_live)
    }

    /// Blocking read for initialization/restoration, completing a pending seek if present.
    /// Returns `true` if a new frame is available; pauses on a source error.
    pub fn advance_blocking(&mut self) -> Result<bool, SourceError> {
        self.advance(true)
    }

    fn advance(&mut self, blocking: bool) -> Result<bool, SourceError> {
        let ready = self
            .pending_seek
            .as_mut()
            .and_then(|seek| seek.ready.take());
        let frame = match ready {
            Some(frame) => Some(frame),
            None => self.read_frame(blocking)?,
        };
        let Some(frame) = frame else { return Ok(false) };
        self.decoded = Some(frame);
        self.decode_backoff_until = None;
        self.frame_index = self
            .pending_seek
            .take()
            .map_or(self.frame_index + 1, |seek| {
                self.playback_anchor = None;
                seek.target + 1
            });
        Ok(true)
    }

    fn read_frame(&mut self, blocking: bool) -> Result<Option<FrameSet>, SourceError> {
        let Some(source) = self.source.as_mut() else {
            return Ok(None);
        };

        let result = if blocking {
            source.next_frame()
        } else {
            source.try_next_frame()
        };
        match result.inspect_err(|_| {
            self.state = PlayState::Paused;
            self.pending_seek = None;
            self.playback_anchor = None;
        })? {
            Some(frame) => Ok(Some(frame.images)),
            None => {
                if source.is_exhausted() {
                    if self.pending_seek.take().is_some() {
                        self.state = PlayState::Paused;
                        self.playback_anchor = None;
                        return Err(SourceError::Read {
                            reason: "no frame available at the requested position".into(),
                        });
                    }
                    self.state = PlayState::Finished;
                }
                Ok(None)
            }
        }
    }

    /// Prepare at most one pending-seek frame set without changing the image selected for rendering.
    pub fn poll_seek(&mut self) -> Result<bool, SourceError> {
        if self
            .pending_seek
            .as_ref()
            .is_none_or(|seek| seek.ready.is_some())
        {
            return Ok(false);
        }
        let Some(frame) = self.read_frame(false)? else {
            if let Some(seek) = self.pending_seek.as_mut() {
                seek.next_poll_at = Instant::now() + SEEK_POLL_INTERVAL;
            }
            return Ok(false);
        };
        self.pending_seek.as_mut().unwrap().ready = Some(frame);
        Ok(true)
    }

    /// Non-blocking playback or prepared-seek advance for the render callback.
    ///
    /// Uses `try_next_frame()` to avoid blocking the UI thread on decode.
    /// Returns `true` if a new frame was consumed; pauses on a source error.
    ///
    /// Timing is drift-free: the ideal frame index is computed from the
    /// wall-clock elapsed time since playback started, so any single
    /// late tick is caught up on the next tick rather than compounding.
    pub fn tick(&mut self) -> Result<bool, SourceError> {
        reco_core::profile_scope!("playback_tick");
        if let Some(seek) = &self.pending_seek {
            return if seek.ready.is_some() {
                self.advance(false)
            } else {
                Ok(false)
            };
        }
        if self.state != PlayState::Playing {
            return Ok(false);
        }

        if self.is_live() || self.frame_duration.is_zero() {
            let advanced = self.advance(false)?;
            if self.is_live() && self.state == PlayState::Playing {
                let poll = self.live_poll_interval();
                self.decode_backoff_until = Some(Instant::now() + poll);
            }
            return Ok(advanced);
        }

        let now = Instant::now();

        // Anchor on the first tick after play/resume/seek.
        let (start, start_frame) = match self.playback_anchor {
            Some(a) => a,
            None => {
                self.playback_anchor = Some((now, self.frame_index));
                (now, self.frame_index)
            }
        };

        // Drift-free target: where the playhead SHOULD be based on wall
        // clock, not based on when the last advance happened.
        let elapsed = now.duration_since(start);
        let frames_since_start = (elapsed.as_secs_f64() / self.frame_duration.as_secs_f64()) as u64;
        let target_frame = start_frame.saturating_add(frames_since_start);

        if self.frame_index >= target_frame {
            // On schedule or ahead — no advance needed this tick.
            return Ok(false);
        }

        const MAX_CATCHUP_FRAMES: u64 = 2;
        let behind = target_frame - self.frame_index;
        let advanced = self.advance(false)?;
        if advanced {
            if behind > MAX_CATCHUP_FRAMES {
                // Drop accumulated stall debt so subsequent ticks pace at 1x instead of
                // bursting queued frames at the UI timer rate.
                self.playback_anchor = Some((now, self.frame_index));
            }
        } else if self.state == PlayState::Playing {
            self.decode_backoff_until = Some(now + Duration::from_millis(4));
        }
        Ok(advanced)
    }

    fn live_poll_interval(&self) -> Duration {
        if self.frame_duration.is_zero() {
            Duration::from_millis(8)
        } else {
            (self.frame_duration / 2).clamp(Duration::from_millis(4), Duration::from_millis(16))
        }
    }

    /// Wall-clock instant when the next playback frame is due, or `None` when not playing.
    ///
    /// Returns `Some(now)` when playback needs its initial anchor or a frame is already due,
    /// pacing redraws to the video's frame rate instead of a fixed high-frequency polling timer.
    pub fn next_frame_deadline(&self, now: Instant) -> Option<Instant> {
        if let Some(seek) = &self.pending_seek {
            // Suppress stale playback deadlines while a seek is still decoding so
            // high-refresh redraws cannot starve `poll_seek()`. Once ready, present now.
            return seek.ready.is_some().then_some(now);
        }
        if self.state != PlayState::Playing {
            return None;
        }
        if self.decoded.is_some() {
            return Some(now);
        }
        if let Some(backoff) = self.decode_backoff_until {
            return Some(if backoff > now { backoff } else { now });
        }
        if self.is_live() || self.frame_duration.is_zero() {
            return Some(now);
        }
        let Some((start, start_frame)) = self.playback_anchor else {
            return Some(now);
        };
        let delta_frames = self
            .frame_index
            .saturating_add(1)
            .saturating_sub(start_frame);
        let offset =
            Duration::from_secs_f64(delta_frames as f64 * self.frame_duration.as_secs_f64())
                + Duration::from_micros(50);
        Some(start + offset)
    }

    /// Stable deadline for polling an unready async seek, or `None` when no seek is decoding.
    pub fn seek_poll_deadline(&self) -> Option<Instant> {
        self.pending_seek
            .as_ref()
            .filter(|seek| seek.ready.is_none())
            .map(|seek| seek.next_poll_at)
    }

    /// Pause active playback without discarding the displayed frame.
    pub fn pause(&mut self) {
        if self.state == PlayState::Playing {
            self.state = PlayState::Paused;
            self.decode_backoff_until = None;
        }
    }

    /// Toggle play/pause and return the new state.
    pub fn toggle(&mut self) -> PlayState {
        match self.state {
            PlayState::Paused | PlayState::Finished => {
                self.state = PlayState::Playing;
                self.playback_anchor = None;
                self.decode_backoff_until = None;
            }
            PlayState::Playing => {
                self.state = PlayState::Paused;
                self.decode_backoff_until = None;
            }
            PlayState::Empty => {}
        }
        self.state
    }

    /// Request a zero-based source frame; [`Self::poll_seek`] prepares it and [`Self::tick`] accepts it during rendering, including while paused.
    /// The current image and its index remain unchanged until that acceptance.
    pub fn seek_frame(&mut self, target: u64) -> Result<(), SourceError> {
        let target = self
            .total_frames
            .map_or(target, |total| target.min(total.saturating_sub(1)));
        if let Some(source) = self.source.as_mut() {
            if self
                .pending_seek
                .as_ref()
                .is_some_and(|seek| seek.target == target)
            {
                return Ok(());
            }
            source.seek(target)?;
            self.pending_seek = Some(PendingSeek {
                target,
                ready: None,
                next_poll_at: Instant::now() + SEEK_POLL_INTERVAL,
            });
            self.decode_backoff_until = None;
            if self.state == PlayState::Finished {
                self.state = PlayState::Paused;
            }
        }
        Ok(())
    }

    /// Whether a requested frame is awaiting acceptance by the render callback.
    pub fn is_seeking(&self) -> bool {
        self.pending_seek.is_some()
    }

    /// Zero-based target of accumulated seek input, or the displayed frame when idle.
    pub fn requested_frame(&self) -> u64 {
        self.pending_seek
            .as_ref()
            .map_or_else(|| self.frame_index.saturating_sub(1), |seek| seek.target)
    }

    pub fn state(&self) -> PlayState {
        self.state
    }

    /// Prepare an incoming selection while keeping the displayed frame on error.
    pub fn prepare_preview(&mut self, session: &mut Session) -> Result<(), SessionError> {
        if let Some(decoded) = self.decoded.take() {
            let (color, rotations) = self.source.as_ref().map_or(Default::default(), |source| {
                (source.yuv_color(), source.camera_rotations())
            });
            match session.prepare_preview_frame(decoded, color, &rotations) {
                Ok(prepared) => self.preview = Some((prepared, self.frame_index)),
                Err(error) => {
                    if let Some((_, index)) = &self.preview {
                        self.frame_index = *index;
                    }
                    self.pause();
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    pub fn preview(&self) -> Option<&PreviewFrame> {
        self.preview.as_ref().map(|(frame, _)| frame)
    }

    #[cfg(test)]
    pub(crate) fn decoded_selection(&self) -> Option<&FrameSet> {
        self.decoded.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn set_preview_for_test(&mut self, frame: PreviewFrame) {
        self.decoded = None;
        self.preview = Some((frame, 0));
        self.state = PlayState::Paused;
    }

    #[cfg(test)]
    pub(crate) fn set_playing_for_test(
        &mut self,
        frame_duration: Duration,
        anchor: Option<(Instant, u64)>,
        frame_index: u64,
    ) {
        self.decoded = None;
        self.pending_seek = None;
        self.frame_duration = frame_duration;
        self.playback_anchor = anchor;
        self.frame_index = frame_index;
        self.decode_backoff_until = None;
        self.state = PlayState::Playing;
    }

    #[cfg(test)]
    pub(crate) fn set_pending_seek_for_test(&mut self, target: u64, next_poll_at: Instant) {
        self.pending_seek = Some(PendingSeek {
            target,
            ready: None,
            next_poll_at,
        });
    }

    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    pub fn total_frames(&self) -> Option<u64> {
        self.total_frames
    }

    pub fn fps(&self) -> f64 {
        self.info.as_ref().map_or(0.0, |i| i.fps)
    }

    pub fn fps_rational(&self) -> Option<(i32, i32)> {
        self.info.as_ref().and_then(|i| i.fps_rational)
    }

    pub fn input_dimensions(&self) -> Option<(u32, u32)> {
        self.source_sizes()?.first().copied()
    }

    pub fn source_sizes(&self) -> Option<&[(u32, u32)]> {
        self.info.as_ref().map(|i| i.stream_sizes())
    }
}

#[cfg(all(test, target_os = "linux"))]
mod native_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use slint::ComponentHandle;
    use std::{cell::RefCell, rc::Rc};

    pub(super) fn finish_seek(playback: &mut Playback) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while playback.is_seeking() {
            assert!(Instant::now() < deadline, "seek did not complete");
            playback.poll_seek().unwrap();
            playback.tick().unwrap();
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    #[ignore = "requires RECO_PLAYBACK_TEST_VIDEO pointing to a video with at least 30 frames"]
    fn pending_seeks_preserve_displayed_pixels_and_accept_only_the_latest_target() {
        let input = FileInput::single(std::env::var("RECO_PLAYBACK_TEST_VIDEO").unwrap());
        let cleanup = reco_io::DecoderCleanup::default();
        let mut playback = Playback::new();
        playback
            .open(
                std::slice::from_ref(&input),
                None,
                FrameSync::ZERO,
                &cleanup,
            )
            .unwrap();
        enum HostCam0 {
            Yuv420p(std::sync::Arc<reco_core::source::Yuv420pData>),
            Nv12(std::sync::Arc<reco_core::source::Nv12Data>),
            P010(std::sync::Arc<reco_core::source::P010Data>),
        }
        impl HostCam0 {
            fn from_frame(frame: &FrameSet) -> Self {
                match frame {
                    FrameSet::Yuv420p(c) => Self::Yuv420p(c[0].clone()),
                    FrameSet::Nv12(c) => Self::Nv12(c[0].clone()),
                    FrameSet::P010(c) => Self::P010(c[0].clone()),
                    _ => panic!("expected host FrameSet"),
                }
            }
            fn same_as(&self, frame: &FrameSet) -> bool {
                match (self, frame) {
                    (Self::Yuv420p(a), FrameSet::Yuv420p(b)) => std::sync::Arc::ptr_eq(a, &b[0]),
                    (Self::Nv12(a), FrameSet::Nv12(b)) => std::sync::Arc::ptr_eq(a, &b[0]),
                    (Self::P010(a), FrameSet::P010(b)) => std::sync::Arc::ptr_eq(a, &b[0]),
                    _ => false,
                }
            }
        }
        let before = HostCam0::from_frame(playback.decoded_selection().unwrap());
        for target in [20, 8, 14] {
            playback.seek_frame(target).unwrap();
            assert_eq!(playback.frame_index(), 1);
            assert_eq!(playback.requested_frame(), target);
            assert!(playback.is_seeking());
            assert_eq!(playback.state(), PlayState::Paused);
            assert!(before.same_as(playback.decoded_selection().unwrap()));
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while !playback.poll_seek().unwrap() {
            assert!(Instant::now() < deadline, "seek did not become ready");
            assert_eq!(playback.frame_index(), 1);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(playback.frame_index(), 1, "decoding is not presentation");
        assert!(before.same_as(playback.decoded_selection().unwrap()));
        assert!(
            !playback.poll_seek().unwrap(),
            "hold only one ready replacement"
        );
        playback.seek_frame(8).unwrap();
        assert!(
            !playback.tick().unwrap(),
            "do not present the superseded ready frame"
        );
        assert_eq!(playback.frame_index(), 1);
        finish_seek(&mut playback);
        assert_eq!(playback.frame_index(), 9);
        playback.seek_frame(14).unwrap();
        finish_seek(&mut playback);
        assert_eq!(playback.frame_index(), 15);
        let mut oracle = reco_io::FileSource::open_host(&[input], FrameSync::ZERO, false).unwrap();
        oracle.seek(14).unwrap();
        match (
            oracle.next_frame().unwrap().unwrap().images,
            playback.decoded_selection().unwrap(),
        ) {
            (FrameSet::Yuv420p(expected), FrameSet::Yuv420p(actual)) => {
                assert_eq!(actual[0].y, expected[0].y);
                assert_eq!(actual[0].u, expected[0].u);
                assert_eq!(actual[0].v, expected[0].v);
            }
            (FrameSet::Nv12(expected), FrameSet::Nv12(actual)) => {
                assert_eq!(actual[0].y_plane(), expected[0].y_plane());
                assert_eq!(actual[0].uv_plane(), expected[0].uv_plane());
            }
            _ => panic!("mismatched or unexpected host frame format"),
        }

        playback.toggle();
        playback.playback_anchor = Some((Instant::now() - Duration::from_secs(60), 0));
        playback.seek_frame(3).unwrap();
        finish_seek(&mut playback);
        assert_eq!(playback.frame_index(), 4);
        assert_eq!(playback.state(), PlayState::Playing);
        assert!(
            playback.playback_anchor.is_none(),
            "waiting must not create catch-up debt"
        );
        playback.pause();
        playback.seek_frame(3).unwrap();
        finish_seek(&mut playback);

        let old_index = playback.frame_index();
        playback.total_frames = None;
        playback.seek_frame(100_000).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            assert!(Instant::now() < deadline, "seek past EOF did not finish");
            if let Err(error) = playback.poll_seek() {
                assert!(error.to_string().contains("requested position"));
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(playback.state(), PlayState::Paused);
        assert!(!playback.is_seeking());
        assert_eq!(
            playback.frame_index(),
            old_index,
            "EOF must not relabel the retained image"
        );
        // The retained image no longer describes the failed source cursor.
        // Selecting it must restore decoding, not treat it as a no-op.
        playback.seek_frame(old_index - 1).unwrap();
        finish_seek(&mut playback);
        assert_eq!(playback.frame_index(), old_index);
        assert!(playback.advance_blocking().unwrap());
        assert_eq!(playback.frame_index(), old_index + 1);
    }

    #[test]
    #[ignore = "requires RECO_PLAYBACK_TEST_VIDEO pointing to a video with at least 30 frames"]
    fn interleaved_seek_readiness_and_presentation_keep_exact_camera_order_and_pixels() {
        use std::hash::{Hash, Hasher};
        fn fingerprint(frame: &FrameSet) -> u64 {
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            match frame {
                FrameSet::Yuv420p(cameras) => {
                    for camera in cameras {
                        camera.size.hash(&mut hash);
                        camera.y.hash(&mut hash);
                        camera.u.hash(&mut hash);
                        camera.v.hash(&mut hash);
                    }
                }
                FrameSet::Nv12(cameras) => {
                    for camera in cameras {
                        camera.size().hash(&mut hash);
                        camera.y_plane().hash(&mut hash);
                        camera.uv_plane().hash(&mut hash);
                    }
                }
                FrameSet::P010(cameras) => {
                    for camera in cameras {
                        camera.size.hash(&mut hash);
                        camera.y.hash(&mut hash);
                        camera.uv.hash(&mut hash);
                    }
                }
                _ => panic!("expected host FrameSet"),
            }
            hash.finish()
        }

        let input = FileInput::single(std::env::var("RECO_PLAYBACK_TEST_VIDEO").unwrap());
        let rate =
            reco_io::FileSource::open_host(std::slice::from_ref(&input), FrameSync::ZERO, true)
                .unwrap()
                .info()
                .fps_rational
                .map(|(n, d)| (n as u32, d as u32))
                .unwrap_or((30, 1));
        for (cameras, offset) in [(1, 0), (2, -3), (2, 3), (3, 0)] {
            let inputs = vec![input.clone(); cameras];
            let sync = FrameSync::from_frames(offset, rate, 0.0).unwrap();
            let mut oracle = reco_io::FileSource::open_host(&inputs, sync, false).unwrap();
            let expected: Vec<_> = (0..24)
                .map(|_| fingerprint(&oracle.next_frame().unwrap().unwrap().images))
                .collect();
            drop(oracle);
            let cleanup = reco_io::DecoderCleanup::default();
            let mut playback = Playback::new();
            playback.open(&inputs, None, sync, &cleanup).unwrap();
            let mut sequence = 0x54321u64;
            for cycle in 0..24 {
                for _ in 0..5 {
                    sequence = sequence.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let target = (sequence >> 32) % expected.len() as u64;
                    playback.seek_frame(target).unwrap();
                    let before = fingerprint(playback.decoded_selection().unwrap());
                    let index = playback.frame_index();
                    playback.poll_seek().unwrap();
                    assert_eq!(playback.frame_index(), index);
                    assert_eq!(fingerprint(playback.decoded_selection().unwrap()), before);
                    if sequence & 1 == 0 && playback.tick().unwrap() {
                        assert_eq!(playback.frame_index(), target + 1);
                        assert_eq!(
                            fingerprint(playback.decoded_selection().unwrap()),
                            expected[target as usize]
                        );
                    }
                }
                let target = playback.requested_frame();
                finish_seek(&mut playback);
                assert_eq!(playback.frame_index(), target + 1, "cycle {cycle}");
                assert_eq!(
                    fingerprint(playback.decoded_selection().unwrap()),
                    expected[target as usize]
                );
                assert_eq!(playback.state(), PlayState::Paused);
            }
        }
    }

    #[test]
    fn end_of_playback_stops_ui_redraws_without_a_new_image() {
        let (app, _) = crate::headless_workspace();
        app.set_playing(true);
        let mut state = crate::AppState::new(crate::settings::GuiSettings::default());
        state.playback.state = PlayState::Finished;
        state.preview_dirty = false;
        let state = Rc::new(RefCell::new(state));
        assert!(!crate::vsync_render_tick(&state, &app.as_weak()));
        assert!(!app.get_playing());
        assert_eq!(app.get_status_text(), "Playback finished");
        app.set_status_text("Updated calibration".into());
        assert!(!crate::vsync_render_tick(&state, &app.as_weak()));
        assert_eq!(app.get_status_text(), "Updated calibration");
    }

    #[test]
    #[ignore = "requires RECO_PLAYBACK_TEST_VIDEO pointing to a short, multi-frame video"]
    fn decoded_eof_stops_ui_playback_and_preserves_the_last_image() {
        let (app, _) = crate::headless_workspace();
        let mut state = crate::AppState::new(crate::settings::GuiSettings::default());
        let path = std::path::PathBuf::from(std::env::var("RECO_PLAYBACK_TEST_VIDEO").unwrap());
        state
            .playback
            .open(
                &[FileInput::single(path)],
                None,
                FrameSync::ZERO,
                &state.decoder_cleanup,
            )
            .unwrap();
        assert_eq!(state.playback.toggle(), PlayState::Playing);
        app.set_playing(true);
        state.preview_dirty = false;
        // Drain frames on every tick to exercise decode and EOF without waiting for wall-clock pacing.
        state.playback.frame_duration = Duration::ZERO;
        let state = Rc::new(RefCell::new(state));
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.get_playing() {
            assert!(Instant::now() < deadline, "playback did not reach EOF");
            crate::vsync_render_tick(&state, &app.as_weak());
            std::thread::sleep(Duration::from_millis(1));
        }
        let state = state.borrow();
        assert_eq!(state.playback.state(), PlayState::Finished);
        assert!(state.playback.frame_index() > 1);
        assert!(state.playback.decoded_selection().is_some());
        assert_eq!(app.get_status_text(), "Playback finished");
    }

    #[test]
    #[ignore = "requires RECO_PLAYBACK_TEST_VIDEO pointing to a short, multi-frame video"]
    fn decoded_error_pauses_ui_playback_and_preserves_the_last_image() {
        let (app, _) = crate::headless_workspace();
        let mut state = crate::AppState::new(crate::settings::GuiSettings::default());
        let path = std::path::PathBuf::from(std::env::var("RECO_PLAYBACK_TEST_VIDEO").unwrap());
        let directory = tempfile::tempdir().unwrap();
        let resized = directory.path().join("resized.mp4");
        // Both segments can be probed. The decoder rejects the dimension
        // change only when playback reaches the second segment.
        let output = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(&path)
            .args([
                "-frames:v",
                "8",
                "-vf",
                "scale=iw+32:ih+32",
                "-c:v",
                "libx264",
                "-threads",
                "2",
            ])
            .arg(&resized)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        state
            .playback
            .open(
                &[FileInput::from_segments(vec![path, resized]).unwrap()],
                None,
                FrameSync::ZERO,
                &state.decoder_cleanup,
            )
            .unwrap();
        assert_eq!(state.playback.toggle(), PlayState::Playing);
        app.set_playing(true);
        state.preview_dirty = false;
        state.playback.frame_duration = Duration::ZERO;
        let state = Rc::new(RefCell::new(state));
        let deadline = Instant::now() + Duration::from_secs(10);
        while !app.get_status_text().starts_with("Error:") {
            assert!(
                Instant::now() < deadline,
                "dimension change did not report an error"
            );
            crate::vsync_render_tick(&state, &app.as_weak());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!app.get_playing());
        assert_eq!(state.borrow().playback.state(), PlayState::Paused);
        let frame = state.borrow().playback.frame_index();
        assert!(frame > 1);
        let status = app.get_status_text();
        for _ in 0..5 {
            assert!(!crate::vsync_render_tick(&state, &app.as_weak()));
        }
        assert_eq!(state.borrow().playback.frame_index(), frame);
        assert!(state.borrow().playback.decoded_selection().is_some());
        assert_eq!(app.get_status_text(), status);
    }

    #[test]
    #[ignore = "requires RECO_PLAYBACK_TEST_VIDEO pointing to a short, multi-frame video"]
    fn replacement_process_exits_without_cuda_cleanup_errors() {
        for _ in 0..3 {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "playback::tests::file_replacement_preserves_playback_on_first_frame_failure",
                    "--ignored",
                    "--test-threads=1",
                ])
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{output:?}");
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("1 passed;"),
                "child did not run the playback test"
            );
            assert!(
                !stderr.lines().any(|line| {
                    (line.contains("cuCtx") || line.contains("cuMem")) && line.contains("failed")
                }),
                "decoder cleanup failed at process exit: {stderr}"
            );
        }
    }

    #[test]
    #[ignore = "requires RECO_PLAYBACK_TEST_VIDEO pointing to a short, multi-frame video"]
    fn file_replacement_preserves_playback_on_first_frame_failure() {
        fn first_y(playback: &Playback) -> &[u8] {
            match playback.decoded_selection().unwrap() {
                FrameSet::Yuv420p(cameras) => &cameras[0].y,
                FrameSet::Nv12(cameras) => cameras[0].y_plane(),
                _ => panic!("expected 8-bit host FrameSet"),
            }
        }
        let path = std::path::PathBuf::from(std::env::var("RECO_PLAYBACK_TEST_VIDEO").unwrap());
        let input = FileInput::single(path.clone());
        let missing = path.with_file_name("missing-playback-test-input.mp4");
        assert!(!missing.exists());
        let cleanup = reco_io::DecoderCleanup::default();
        let mut playback = Playback::new();
        playback
            .open(
                &[input.clone(), input.clone()],
                None,
                FrameSync::ZERO,
                &cleanup,
            )
            .unwrap();
        if std::env::var_os("RECO_REQUIRE_CUDA").is_some() {
            let Some(source) = &playback.source else {
                panic!("file source")
            };
            assert!(
                source.decode_mode().starts_with("CUDA"),
                "{}",
                source.decode_mode()
            );
        }
        let total_frames = playback.total_frames().unwrap();
        for target in [
            total_frames * 6 / 10,
            total_frames / 10,
            total_frames * 8 / 10,
            0,
        ] {
            playback.seek_frame(target).unwrap();
            finish_seek(&mut playback);
            assert!(playback.decoded_selection().is_some());
            assert_eq!(playback.frame_index(), target + 1);
        }
        let before = first_y(&playback).to_vec();
        let index = playback.frame_index();
        let total = playback.total_frames();
        let past_end =
            FrameSync::with_offset_us(reco_core::calibration::MAX_SYNC_OFFSET_US).unwrap();
        // The probe rejects a missing segment before the candidate starts.
        let broken = FileInput::from_segments(vec![path, missing]).unwrap();
        let error = playback
            .open(&[input.clone(), broken], None, past_end, &cleanup)
            .unwrap_err();
        assert!(matches!(error, SourceError::Init { .. }), "{error}");
        assert_eq!(playback.frame_index(), index);
        assert_eq!(playback.total_frames(), total);
        assert_eq!(first_y(&playback), before);
        let error = playback
            .open(&[input.clone(), input.clone()], None, past_end, &cleanup)
            .unwrap_err();
        assert!(matches!(error, SourceError::Read { .. }), "{error}");
        assert_eq!(first_y(&playback), before);
        assert!(playback.advance_blocking().unwrap());
        playback
            .open(
                &[input.clone(), input.clone()],
                None,
                FrameSync::with_offset_us(33_333).unwrap(),
                &cleanup,
            )
            .unwrap();
        assert_eq!(playback.frame_index(), 1);
        assert_eq!(playback.state(), PlayState::Paused);
        playback
            .open(&[input], None, FrameSync::ZERO, &cleanup)
            .unwrap();
        playback
            .seek_frame(playback.total_frames().unwrap() / 2)
            .unwrap();
        assert!(playback.advance_blocking().unwrap());
        let camera_count = match playback.decoded_selection().unwrap() {
            FrameSet::Yuv420p(cameras) => cameras.len(),
            FrameSet::Nv12(cameras) => cameras.len(),
            FrameSet::P010(cameras) => cameras.len(),
            _ => panic!("expected host FrameSet"),
        };
        assert_eq!(camera_count, 1);
    }

    #[test]
    fn stall_reanchors_playback_instead_of_fast_forward_burst() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pacing.mkv");
        let cfg = reco_io::ffmpeg::encoder::EncoderConfig {
            encoder_name: Some("ffv1".into()),
            container: reco_io::output::Container::Mkv,
            gop_size: Some(1),
            ..Default::default()
        };
        let mut enc = reco_io::ffmpeg::encoder::VideoEncoder::new(
            &path,
            64,
            64,
            ffmpeg_next::Rational(30, 1),
            &cfg,
        )
        .unwrap();
        let mut nv12 = vec![128u8; 64 * 64 * 3 / 2];
        for i in 0..12u8 {
            nv12[..64 * 64].fill(32 + i * 12);
            enc.write_nv12_frame(&nv12, None).unwrap();
        }
        enc.finish().unwrap();

        let cleanup = reco_io::DecoderCleanup::default();
        let mut playback = Playback::new();
        playback
            .open(&[FileInput::single(path)], None, FrameSync::ZERO, &cleanup)
            .unwrap();
        assert_eq!(playback.toggle(), PlayState::Playing);

        let deadline = Instant::now() + Duration::from_secs(5);
        let start_frame = playback.frame_index();

        // Small 1-frame jitter preserves the original drift-free anchor.
        let jitter_anchor = Instant::now() - (playback.frame_duration + Duration::from_millis(2));
        playback.playback_anchor = Some((jitter_anchor, start_frame));
        while !playback.tick().unwrap() {
            assert!(Instant::now() < deadline, "decoder did not yield frame");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(playback.frame_index(), start_frame + 1);
        assert_eq!(
            playback.playback_anchor,
            Some((jitter_anchor, start_frame)),
            "1-frame jitter must keep the drift-free anchor"
        );

        // A large stall (>2 frames behind) must advance one frame and re-anchor so
        // immediate subsequent ticks do not burst through queued frames.
        let stalled_frame = playback.frame_index();
        let stalled_anchor = Instant::now() - Duration::from_secs(1);
        playback.playback_anchor = Some((stalled_anchor, stalled_frame));
        while !playback.tick().unwrap() {
            assert!(
                Instant::now() < deadline,
                "decoder did not yield stalled frame"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(playback.frame_index(), stalled_frame + 1);
        assert_ne!(
            playback.playback_anchor,
            Some((stalled_anchor, stalled_frame)),
            "stall must re-anchor playback clock"
        );
        for _ in 0..5 {
            assert!(
                !playback.tick().unwrap(),
                "must not burst queued frames immediately after stall recovery"
            );
        }
        assert_eq!(playback.frame_index(), stalled_frame + 1);

        // Zero frame_duration advances continuously to EOF (used by drain tests).
        playback.frame_duration = Duration::ZERO;
        while playback.state() == PlayState::Playing {
            assert!(
                Instant::now() < deadline,
                "zero-duration playback did not reach EOF"
            );
            let _ = playback.tick().unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(playback.state(), PlayState::Finished);
        assert_eq!(playback.frame_index(), 12);
    }
}
