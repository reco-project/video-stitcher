//! Scoped ownership of retired decoder/capture workers.

#[cfg(feature = "ffmpeg")]
use std::sync::{Arc, Mutex, Weak};
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
use std::thread::JoinHandle;

/// Defers worker teardown until this scope is dropped.
///
/// Pass via [`crate::SourceOpenOptions::with_cleanup`] or [`crate::OpenedSource::defer_cleanup`]
/// so replacing or dropping a source does not block interactive callers on native teardown.
/// Drop sources before this scope; sources that outlive the scope join on their own drop.
#[derive(Default)]
pub struct DecoderCleanup {
    #[cfg(feature = "ffmpeg")]
    retired: Arc<Retired>,
}

#[cfg(feature = "ffmpeg")]
#[derive(Default)]
struct Retired(Mutex<Vec<JoinHandle<()>>>);

#[cfg(feature = "ffmpeg")]
impl Retired {
    fn push(&self, worker: JoinHandle<()>) {
        let mut workers = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < workers.len() {
            if workers[i].is_finished() {
                join(workers.swap_remove(i));
            } else {
                i += 1;
            }
        }
        workers.push(worker);
    }
}

#[cfg(feature = "ffmpeg")]
impl Drop for Retired {
    fn drop(&mut self) {
        for worker in self
            .0
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
        {
            join(worker);
        }
    }
}

/// Owned worker join handle that either joins immediately or retires into a [`DecoderCleanup`].
/// Must be dropped after disconnecting the worker's queues/stop signal.
#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
#[derive(Default)]
pub(crate) struct DecoderTask {
    worker: Option<JoinHandle<()>>,
    #[cfg(feature = "ffmpeg")]
    retired: Weak<Retired>,
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
impl DecoderTask {
    pub(crate) fn new(worker: JoinHandle<()>) -> Self {
        Self {
            worker: Some(worker),
            #[cfg(feature = "ffmpeg")]
            retired: Weak::new(),
        }
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn set_worker(&mut self, worker: JoinHandle<()>) {
        debug_assert!(self.worker.is_none());
        self.worker = Some(worker);
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn defer_to(&mut self, cleanup: &DecoderCleanup) {
        self.retired = Arc::downgrade(&cleanup.retired);
    }

    /// Join immediately, returning `Err(())` if the worker panicked.
    #[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
    pub(crate) fn join_now(&mut self) -> Result<(), ()> {
        self.worker
            .take()
            .map_or(Ok(()), |w| w.join().map_err(|_| ()))
    }
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
impl Drop for DecoderTask {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            #[cfg(feature = "ffmpeg")]
            if let Some(retired) = self.retired.upgrade() {
                retired.push(worker);
                return;
            }
            join(worker);
        }
    }
}

#[cfg(any(feature = "ffmpeg", feature = "gstreamer"))]
fn join(worker: JoinHandle<()>) {
    if worker.join().is_err() {
        log::error!("decode worker panicked during cleanup");
    }
}

#[cfg(all(test, feature = "ffmpeg"))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc::{TryRecvError, channel};
    use std::time::{Duration, Instant};

    #[test]
    fn cleanup_defers_retires_prunes_and_falls_back_when_scope_dropped() {
        let cleanup = DecoderCleanup::default();
        let cleaned = Arc::new(AtomicUsize::new(0));
        let mut releases = Vec::new();
        for _ in 0..2 {
            let (tx, rx) = channel();
            let done = cleaned.clone();
            let mut task = DecoderTask::new(std::thread::spawn(move || {
                rx.recv().unwrap();
                done.fetch_add(1, Ordering::Relaxed);
            }));
            task.defer_to(&cleanup);
            drop(task);
            releases.push(tx);
        }
        assert_eq!(cleanup.retired.0.lock().unwrap().len(), 2);

        let (done_tx, done_rx) = channel();
        let closer = std::thread::spawn(move || {
            drop(cleanup);
            done_tx.send(()).unwrap();
        });
        assert!(matches!(done_rx.try_recv(), Err(TryRecvError::Empty)));
        for tx in releases {
            tx.send(()).unwrap();
        }
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        closer.join().unwrap();
        assert_eq!(cleaned.load(Ordering::Relaxed), 2);

        // Outliving scope falls back to synchronous join on drop.
        let outlived = Arc::new(AtomicBool::new(false));
        let flag = outlived.clone();
        let scope = DecoderCleanup::default();
        let mut task = DecoderTask::new(std::thread::spawn(move || {
            flag.store(true, Ordering::Relaxed);
        }));
        task.defer_to(&scope);
        drop(scope);
        drop(task);
        assert!(outlived.load(Ordering::Relaxed));

        // Finished handles are pruned as new ones retire.
        let scope = DecoderCleanup::default();
        for _ in 0..32 {
            let w = std::thread::spawn(|| {});
            let deadline = Instant::now() + Duration::from_secs(5);
            while !w.is_finished() {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            scope.retired.push(w);
            assert_eq!(scope.retired.0.lock().unwrap().len(), 1);
        }
    }
}
