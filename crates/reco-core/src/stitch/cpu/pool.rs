//! Persistent panic-safe worker pool for dynamic CPU stripe dispatch.
//!
//! Spawns `N - 1` OS worker threads lazily on the first parallel frame and reuses them
//! across all subsequent frames, with the calling thread participating as worker `0`.
//! Every worker and the caller wrap task execution in [`std::panic::catch_unwind`] and
//! wait for all workers to finish before returning, preserving borrowed-slice soundness.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type ErasedTask = *const (dyn Fn(usize) + Sync);

struct DispatchState {
    generation: u64,
    func: Option<ErasedTask>,
    total_tasks: usize,
    shutdown: bool,
}

// SAFETY: `DispatchState::func` points to a `Sync` closure whose lifetime spans the
// entire dispatch (`execute()` waits for `remaining == 0` before clearing `func` and returning).
unsafe impl Send for DispatchState {}

struct CompletionState {
    remaining: usize,
    panic_payload: Option<Box<dyn Any + Send>>,
}

struct Shared {
    dispatch: Mutex<DispatchState>,
    wake: Condvar,
    next_task: AtomicUsize,
    cancel: AtomicBool,
    completion: Mutex<CompletionState>,
    done: Condvar,
}

impl Shared {
    fn run_loop(&self, f: &(dyn Fn(usize) + Sync), total: usize) -> Option<Box<dyn Any + Send>> {
        loop {
            if self.cancel.load(Ordering::Relaxed) {
                return None;
            }
            let idx = self.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= total {
                return None;
            }
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f(idx))) {
                self.cancel.store(true, Ordering::Relaxed);
                return Some(payload);
            }
        }
    }

    fn worker_main(&self) {
        let mut seen_gen = 0u64;
        loop {
            let (func_ptr, total) = {
                let mut guard = self.dispatch.lock().unwrap_or_else(|e| e.into_inner());
                while !guard.shutdown && guard.generation == seen_gen {
                    guard = self.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                if guard.shutdown {
                    return;
                }
                seen_gen = guard.generation;
                (
                    guard.func.expect("dispatched generation has task"),
                    guard.total_tasks,
                )
            };

            // SAFETY: `execute()` keeps the closure alive and pinned on its stack until
            // every active worker decrements `completion.remaining` to 0 and signals `done`.
            let func_ref: &(dyn Fn(usize) + Sync) = unsafe { &*func_ptr };
            let mut panic_payload = self.run_loop(func_ref, total);

            {
                let mut comp = self.completion.lock().unwrap_or_else(|e| e.into_inner());
                if comp.panic_payload.is_none() {
                    comp.panic_payload = panic_payload.take();
                }
                comp.remaining -= 1;
                if comp.remaining == 0 {
                    self.done.notify_one();
                }
            }
            // Drop any secondary panic payload only after notifying completion, bounding nested
            // panics so a pathological payload destructor can never terminate a persistent worker.
            if let Some(discard) = panic_payload {
                drop_panic_payload_safely(discard);
            }
        }
    }
}

/// Drop a secondary panic payload without letting panicking destructors (or nested panicking
/// destructors) unwind out of a persistent pool worker or caller cleanup path.
fn drop_panic_payload_safely(mut payload: Box<dyn Any + Send>) {
    for _ in 0..4 {
        match catch_unwind(AssertUnwindSafe(move || drop(payload))) {
            Ok(()) => return,
            Err(nested) => payload = nested,
        }
    }
    std::mem::forget(payload);
}

/// Persistent worker pool reusing OS threads across frames with dynamic stripe claiming.
pub(crate) struct CpuWorkerPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl CpuWorkerPool {
    /// Create a worker pool targeting `total_workers` threads (including the calling thread).
    ///
    /// Thread spawn failures are tolerated gracefully; `handles.len()` reflects the actual
    /// number of live background workers, and the calling thread always executes tasks.
    pub(crate) fn new(total_workers: usize) -> Self {
        Self::with_spawn_limit(total_workers, usize::MAX)
    }

    pub(crate) fn with_spawn_limit(total_workers: usize, max_spawns: usize) -> Self {
        let shared = Arc::new(Shared {
            dispatch: Mutex::new(DispatchState {
                generation: 0,
                func: None,
                total_tasks: 0,
                shutdown: false,
            }),
            wake: Condvar::new(),
            next_task: AtomicUsize::new(0),
            cancel: AtomicBool::new(false),
            completion: Mutex::new(CompletionState {
                remaining: 0,
                panic_payload: None,
            }),
            done: Condvar::new(),
        });

        let target_bg = total_workers.saturating_sub(1).min(max_spawns);
        let mut handles = Vec::with_capacity(target_bg);
        for idx in 0..target_bg {
            let s = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("reco-cpu-{idx}"))
                .spawn(move || s.worker_main())
            {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        Self { shared, handles }
    }

    /// Total number of executing threads (background workers + calling thread).
    #[cfg(test)]
    #[inline]
    pub(crate) fn worker_count(&self) -> usize {
        self.handles.len() + 1
    }

    /// Execute `f(task_idx)` for every `task_idx in 0..task_count` across the pool.
    ///
    /// Dynamic claiming balances uneven stripes (black bars, seams, RGSS zones).
    /// Panics in any worker or on the calling thread are caught, all workers are joined
    /// for the current generation before clearing the borrowed closure, and the first
    /// panic is resumed on the calling thread.
    pub(crate) fn for_each_task(&mut self, task_count: usize, f: impl Fn(usize) + Sync) {
        if task_count == 0 {
            return;
        }
        let bg_workers = self.handles.len();
        if bg_workers == 0 || task_count == 1 {
            for idx in 0..task_count {
                f(idx);
            }
            return;
        }

        // Erase only the lifetime of `&dyn Fn(usize) + Sync`.
        // SAFETY: We wait for all `bg_workers` to complete and clear `dispatch.func`
        // before returning or unwinding from this function, so the reference remains
        // strictly valid for the entire duration any worker can dereference it.
        let trait_obj: &(dyn Fn(usize) + Sync) = &f;
        let erased: ErasedTask = unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync)>(
                trait_obj as *const _,
            )
        };

        self.shared.next_task.store(0, Ordering::Relaxed);
        self.shared.cancel.store(false, Ordering::Relaxed);
        {
            let mut comp = self
                .shared
                .completion
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            comp.remaining = bg_workers;
            comp.panic_payload = None;
        }
        {
            let mut disp = self
                .shared
                .dispatch
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            disp.func = Some(erased);
            disp.total_tasks = task_count;
            disp.generation = disp.generation.wrapping_add(1);
            self.shared.wake.notify_all();
        }

        // Calling thread participates as worker 0.
        let caller_panic = self.shared.run_loop(trait_obj, task_count);

        // Wait until all background workers have exited `run_loop` and stopped reading `erased`.
        let worker_panic = {
            let mut comp = self
                .shared
                .completion
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            while comp.remaining > 0 {
                comp = self
                    .shared
                    .done
                    .wait(comp)
                    .unwrap_or_else(|e| e.into_inner());
            }
            comp.panic_payload.take()
        };

        {
            let mut disp = self
                .shared
                .dispatch
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            disp.func = None;
            disp.total_tasks = 0;
        }

        match (caller_panic, worker_panic) {
            (Some(payload), secondary) => {
                if let Some(discard) = secondary {
                    drop_panic_payload_safely(discard);
                }
                resume_unwind(payload);
            }
            (None, Some(payload)) => resume_unwind(payload),
            (None, None) => {}
        }
    }
}

impl Drop for CpuWorkerPool {
    fn drop(&mut self) {
        {
            let mut disp = self
                .shared
                .dispatch
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            disp.shutdown = true;
            disp.func = None;
            self.shared.wake.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::time::{Duration, Instant};

    #[test]
    fn pool_runs_concurrently_reuses_threads_and_handles_spawn_limits() {
        let mut inline = CpuWorkerPool::with_spawn_limit(8, 0);
        assert_eq!(inline.worker_count(), 1);
        let hits = AtomicU32::new(0);
        inline.for_each_task(17, |_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 17);

        let mut pool = CpuWorkerPool::with_spawn_limit(4, 3);
        assert_eq!(pool.worker_count(), 4);

        // Rendezvous across two concurrent tasks to prove workers execute in parallel.
        let gate = Mutex::new((0usize, false, false));
        let cv = Condvar::new();
        let timeout = Duration::from_secs(2);
        pool.for_each_task(4, |idx| {
            if idx < 2 {
                let mut g = gate.lock().unwrap();
                g.0 += 1;
                if g.0 >= 2 {
                    g.1 = true;
                    cv.notify_all();
                } else {
                    let deadline = Instant::now() + timeout;
                    while !g.1 && !g.2 {
                        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                            g.2 = true;
                            break;
                        };
                        let (next, res) = cv.wait_timeout(g, rem).unwrap();
                        g = next;
                        if res.timed_out() && !g.1 {
                            g.2 = true;
                            break;
                        }
                    }
                }
            }
        });
        let final_gate = gate.lock().unwrap();
        assert!(final_gate.1 && !final_gate.2);

        // Reuse the same pool across multiple generations with borrowed mutable slices.
        let mut data = vec![0u32; 64];
        for iter_gen in 1..=5u32 {
            let ptr = data.as_mut_ptr() as usize;
            pool.for_each_task(64, |i| {
                // SAFETY: each task index `i` is claimed by at most one thread.
                unsafe {
                    *(ptr as *mut u32).add(i) = iter_gen * 100 + i as u32;
                }
            });
            for (i, &v) in data.iter().enumerate() {
                assert_eq!(v, iter_gen * 100 + i as u32);
            }
        }
    }

    #[test]
    fn pool_propagates_worker_panic_cleanly_and_remains_reusable() {
        let mut pool = CpuWorkerPool::with_spawn_limit(4, 3);
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            pool.for_each_task(32, |idx| {
                if idx == 7 {
                    panic!("deliberate test panic");
                }
            });
        }));
        assert!(panicked.is_err());

        // Pool must still be healthy and usable on the next dispatch.
        let sum = AtomicU32::new(0);
        pool.for_each_task(20, |idx| {
            sum.fetch_add(idx as u32, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (0..20u32).sum::<u32>());
    }

    #[test]
    fn pool_survives_concurrent_panics_with_panicking_payload_destructors() {
        struct RecursiveBomb;
        impl Drop for RecursiveBomb {
            fn drop(&mut self) {
                std::panic::panic_any(RecursiveBomb);
            }
        }

        let mut pool = CpuWorkerPool::with_spawn_limit(4, 3);
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            pool.for_each_task(16, |_idx| {
                std::panic::panic_any(RecursiveBomb);
            });
        }));
        let Err(primary) = panicked else {
            panic!("expected panic");
        };
        drop_panic_payload_safely(primary);

        // All background workers must remain alive and reusable on subsequent dispatches.
        let count = AtomicU32::new(0);
        pool.for_each_task(32, |_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 32);
    }
}
