//! Dedicated bounded background worker for non-blocking preview coverage builds.
//!
//! Keeps at most one latest-wins pending request and one completed result keyed
//! by monotonic revision so rapid rig/lens slider edits immediately supersede
//! stale work without stalling the Slint UI thread.

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use reco_core::calibration::Calibration;
use reco_core::geometry::RenderPose;
use reco_core::render::viewport::ViewportSize;
use reco_core::session::PreparedCoverage;

type BuilderFn = Arc<dyn Fn(&Calibration, &ViewportSize) -> PreparedCoverage + Send + Sync>;

struct CoverageRequest {
    revision: u64,
    calibration: Calibration,
    viewport: ViewportSize,
    pose: RenderPose,
}

pub(crate) struct CompletedCoverage {
    pub(crate) prepared: PreparedCoverage,
    pub(crate) requested_pose: RenderPose,
    pub(crate) fitted_pose: Option<RenderPose>,
}

pub(crate) enum CoveragePoll {
    /// No completed result yet (either idle or build still running).
    Pending,
    /// Latest requested coverage build completed.
    Ready(Box<CompletedCoverage>),
    /// The worker panicked while running the sole in-flight request; dead thread was cleared.
    WorkerPanicked,
}

struct WorkerState {
    pending: Option<CoverageRequest>,
    completed: Option<CompletedCoverage>,
    latest_revision: u64,
    shutdown: bool,
    alive: bool,
    in_flight: bool,
    panicked: bool,
}

struct Shared {
    state: Mutex<WorkerState>,
    wake: Condvar,
}

fn lock_state(shared: &Shared) -> MutexGuard<'_, WorkerState> {
    shared
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct WorkerExitGuard<'a>(&'a Shared);

impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        let mut state = lock_state(self.0);
        state.alive = false;
        if state.in_flight {
            state.in_flight = false;
            state.panicked = true;
        }
    }
}

/// Bounded single-thread background builder for preview [`PreparedCoverage`].
pub(crate) struct CoverageWorker {
    shared: Arc<Shared>,
    builder: BuilderFn,
    handle: Option<JoinHandle<()>>,
}

impl CoverageWorker {
    /// Create a worker that builds coverage via [`PreparedCoverage::build`].
    pub(crate) fn new() -> Self {
        Self::with_builder(Arc::new(PreparedCoverage::build))
    }

    pub(crate) fn with_builder(builder: BuilderFn) -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(WorkerState {
                    pending: None,
                    completed: None,
                    latest_revision: 0,
                    shutdown: false,
                    alive: false,
                    in_flight: false,
                    panicked: false,
                }),
                wake: Condvar::new(),
            }),
            builder,
            handle: None,
        }
    }

    /// Enqueue a latest-wins coverage build, superseding any queued or unpolled result.
    pub(crate) fn request(
        &mut self,
        calibration: &Calibration,
        viewport: ViewportSize,
        pose: RenderPose,
    ) -> u64 {
        let mut stripped = calibration.clone();
        stripped.metadata = None;
        stripped.archive.clear();

        let revision = {
            let mut state = lock_state(&self.shared);
            state.shutdown = false;
            state.panicked = false;
            state.latest_revision = state.latest_revision.wrapping_add(1);
            let rev = state.latest_revision;
            state.pending = Some(CoverageRequest {
                revision: rev,
                calibration: stripped,
                viewport,
                pose,
            });
            state.completed = None;
            rev
        };
        self.ensure_spawned();
        self.shared.wake.notify_one();
        revision
    }

    /// Discard any queued, in-flight, or unpolled result without spawning a thread.
    pub(crate) fn invalidate(&mut self) {
        let mut state = lock_state(&self.shared);
        state.latest_revision = state.latest_revision.wrapping_add(1);
        state.pending = None;
        state.completed = None;
        state.panicked = false;
    }

    /// Non-blocking poll for the latest completed coverage build.
    ///
    /// Detects a crashed worker thread: if superseding work is pending, respawns
    /// immediately; if the sole in-flight request panicked with nothing queued,
    /// cleans up the dead handle and reports [`CoveragePoll::WorkerPanicked`].
    pub(crate) fn poll(&mut self) -> CoveragePoll {
        let (completed, needs_respawn, lone_panic) = {
            let mut state = lock_state(&self.shared);
            if let Some(done) = state.completed.take() {
                state.panicked = false;
                (Some(done), false, false)
            } else {
                let dead =
                    !state.alive || self.handle.as_ref().is_some_and(JoinHandle::is_finished);
                if state.pending.is_some() && dead {
                    state.panicked = false;
                    (None, true, false)
                } else if state.panicked && dead {
                    state.panicked = false;
                    (None, false, true)
                } else {
                    (None, false, false)
                }
            }
        };
        if let Some(done) = completed {
            return CoveragePoll::Ready(Box::new(done));
        }
        if needs_respawn {
            self.ensure_spawned();
            self.shared.wake.notify_one();
            return CoveragePoll::Pending;
        }
        if lone_panic {
            if let Some(dead) = self.handle.take() {
                let _ = dead.join();
            }
            return CoveragePoll::WorkerPanicked;
        }
        CoveragePoll::Pending
    }

    /// Stop and join the background worker thread, if one was spawned.
    pub(crate) fn shutdown(&mut self) {
        {
            let mut state = lock_state(&self.shared);
            state.shutdown = true;
            state.pending = None;
            state.completed = None;
            state.panicked = false;
            state.latest_revision = state.latest_revision.wrapping_add(1);
        }
        self.shared.wake.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    fn ensure_spawned(&mut self) {
        let needs_respawn = match self.handle.as_ref() {
            None => true,
            Some(handle) => {
                let alive = lock_state(&self.shared).alive;
                handle.is_finished() || !alive
            }
        };
        if !needs_respawn {
            return;
        }
        if let Some(dead) = self.handle.take() {
            log::warn!("Coverage worker thread stopped unexpectedly; respawning");
            let _ = dead.join();
        }
        {
            let mut state = lock_state(&self.shared);
            state.shutdown = false;
            state.alive = true;
            state.in_flight = false;
        }
        let shared = Arc::clone(&self.shared);
        let builder = Arc::clone(&self.builder);
        let handle = std::thread::Builder::new()
            .name("reco-gui-coverage".into())
            .spawn(move || worker_loop(&shared, &builder))
            .expect("spawn coverage worker thread");
        self.handle = Some(handle);
    }
}

impl Drop for CoverageWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(shared: &Shared, builder: &BuilderFn) {
    let _exit_guard = WorkerExitGuard(shared);
    loop {
        let req = {
            let mut state = lock_state(shared);
            while !state.shutdown && state.pending.is_none() {
                state = shared
                    .wake
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            if state.shutdown {
                return;
            }
            state.in_flight = true;
            state.pending.take().expect("pending request present")
        };

        let prepared = builder(&req.calibration, &req.viewport);
        let fitted_pose = prepared.constrain_pose(req.pose, req.pose).ok();

        let mut state = lock_state(shared);
        state.in_flight = false;
        if state.shutdown {
            return;
        }
        if state.latest_revision == req.revision {
            state.completed = Some(CompletedCoverage {
                prepared,
                requested_pose: req.pose,
                fitted_pose,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::{Framing, Lens};
    use reco_core::projection::Cylinder;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    fn test_calibration() -> Calibration {
        Calibration::new(
            vec![Lens::flat(64, 36)],
            Cylinder::default(),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        )
    }

    #[test]
    fn worker_respawns_after_builder_panic() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_for_builder = Arc::clone(&calls);
        let mut worker = CoverageWorker::with_builder(Arc::new(move |cal, vp| {
            if calls_for_builder.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("simulated coverage builder panic");
            }
            PreparedCoverage::build(cal, vp)
        }));

        let cal = test_calibration();
        let vp = ViewportSize {
            width: 64,
            height: 36,
        };

        // First request panics on the worker thread.
        worker.request(&cal, vp.clone(), RenderPose::default());
        let deadline = Instant::now() + Duration::from_secs(5);
        while !worker.handle.as_ref().is_some_and(JoinHandle::is_finished) {
            assert!(
                Instant::now() < deadline,
                "first worker thread did not finish after panic"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        // Polling after a lone in-flight panic surfaces WorkerPanicked and clears the dead
        // handle so callers never remain stuck thinking a build is still in flight.
        assert!(matches!(worker.poll(), CoveragePoll::WorkerPanicked));
        assert!(worker.handle.is_none());
        assert!(matches!(worker.poll(), CoveragePoll::Pending));

        // Next request respawns cleanly and completes.
        worker.request(&cal, vp, RenderPose::default());
        let mut completed = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        while completed.is_none() {
            assert!(
                Instant::now() < deadline,
                "respawned worker did not complete second request"
            );
            if let CoveragePoll::Ready(done) = worker.poll() {
                completed = Some(done);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(completed.is_some());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn worker_recovers_pending_request_queued_during_panic() {
        let calls = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let calls_for_builder = Arc::clone(&calls);

        let mut worker = CoverageWorker::with_builder(Arc::new(move |cal, vp| {
            if calls_for_builder.fetch_add(1, Ordering::SeqCst) == 0 {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
                panic!("simulated concurrent coverage builder panic");
            }
            PreparedCoverage::build(cal, vp)
        }));

        let cal = test_calibration();
        let vp = ViewportSize {
            width: 64,
            height: 36,
        };

        worker.request(&cal, vp.clone(), RenderPose::default());
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker entered first request");

        // Enqueue a superseding request while the worker is still alive, then trigger panic.
        worker.request(&cal, vp, RenderPose::default());
        let _ = release_tx.send(());

        // Polling detects the dead thread with pending work and respawns it.
        let mut completed = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        while completed.is_none() {
            assert!(
                Instant::now() < deadline,
                "pending request was not recovered after concurrent panic"
            );
            if let CoveragePoll::Ready(done) = worker.poll() {
                completed = Some(done);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(completed.is_some());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}
