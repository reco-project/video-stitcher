//! Dedicated bounded background worker for non-blocking preview coverage builds.
//!
//! Keeps at most one latest-wins pending request and one completed result keyed
//! by monotonic revision so rapid rig/lens slider edits immediately supersede
//! stale work without stalling the Slint UI thread.

use std::sync::{Arc, Condvar, Mutex};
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

struct WorkerState {
    pending: Option<CoverageRequest>,
    completed: Option<CompletedCoverage>,
    latest_revision: u64,
    shutdown: bool,
}

struct Shared {
    state: Mutex<WorkerState>,
    wake: Condvar,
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
            let mut state = self
                .shared
                .state
                .lock()
                .expect("coverage worker lock poisoned");
            state.shutdown = false;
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
        let mut state = self
            .shared
            .state
            .lock()
            .expect("coverage worker lock poisoned");
        state.latest_revision = state.latest_revision.wrapping_add(1);
        state.pending = None;
        state.completed = None;
    }

    /// Non-blocking poll for the latest completed coverage build.
    pub(crate) fn take_completed(&self) -> Option<CompletedCoverage> {
        let mut state = self
            .shared
            .state
            .lock()
            .expect("coverage worker lock poisoned");
        state.completed.take()
    }

    /// Stop and join the background worker thread, if one was spawned.
    pub(crate) fn shutdown(&mut self) {
        {
            let mut state = self
                .shared
                .state
                .lock()
                .expect("coverage worker lock poisoned");
            state.shutdown = true;
            state.pending = None;
            state.completed = None;
            state.latest_revision = state.latest_revision.wrapping_add(1);
        }
        self.shared.wake.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    fn ensure_spawned(&mut self) {
        if self.handle.is_some() {
            return;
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
    loop {
        let req = {
            let mut state = shared.state.lock().expect("coverage worker lock poisoned");
            while !state.shutdown && state.pending.is_none() {
                state = shared.wake.wait(state).expect("coverage worker wait");
            }
            if state.shutdown {
                return;
            }
            state.pending.take().expect("pending request present")
        };

        let prepared = builder(&req.calibration, &req.viewport);
        let fitted_pose = prepared.constrain_pose(req.pose, req.pose).ok();

        let mut state = shared.state.lock().expect("coverage worker lock poisoned");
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
