//! Bounded decode streams with restartable coordinator and explicit completion/failure.

use std::sync::mpsc::{
    Receiver as MpscReceiver, SyncSender, TryRecvError as MpscTryRecv, sync_channel,
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded, select_biased};
use reco_core::source::SourceError;

pub(crate) type Message<T> = Result<Option<T>, SourceError>;

/// Generation-wide cancel signal. Disconnecting the sole sender wakes every waiter.
#[derive(Clone)]
pub(crate) struct Cancel {
    sender: Arc<Mutex<Option<Sender<()>>>>,
    pub(crate) signal: Receiver<()>,
}

impl Cancel {
    pub(crate) fn new() -> Self {
        let (sender, signal) = bounded(0);
        Self {
            sender: Arc::new(Mutex::new(Some(sender))),
            signal,
        }
    }

    fn cancel(&self) {
        self.sender.lock().unwrap().take();
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.signal.try_recv() == Err(TryRecvError::Disconnected)
    }
}

pub(crate) fn disconnected() -> SourceError {
    read_error("decode worker disconnected without a terminal result")
}

fn read_error(reason: impl Into<String>) -> SourceError {
    SourceError::Read {
        reason: reason.into(),
    }
}

type Run<T> = Box<dyn FnOnce(&SyncSender<Message<T>>, &Cancel) -> Result<(), SourceError> + Send>;

struct Request<T> {
    run: Run<T>,
    tx: SyncSender<Message<T>>,
    stop: Cancel,
}

struct Pending<T> {
    request: Option<Request<T>>,
    closed: bool,
}

/// One coordinator and one coalesced pending replacement per file source.
pub(crate) struct Restartable<T> {
    rx: MpscReceiver<Message<T>>,
    stop: Cancel,
    pending: Arc<(Mutex<Pending<T>>, Condvar)>,
}

impl<T: Send + 'static> Restartable<T> {
    pub(crate) fn new(
        run: impl FnOnce(&SyncSender<Message<T>>, &Cancel) -> Result<(), SourceError> + Send + 'static,
    ) -> Result<(Self, JoinHandle<()>), SourceError> {
        let (request, rx) = Self::request(run);
        let stop = request.stop.clone();
        let pending = Arc::new((
            Mutex::new(Pending {
                request: Some(request),
                closed: false,
            }),
            Condvar::new(),
        ));
        let work = pending.clone();
        let worker = std::thread::Builder::new()
            .name("decode_zip".into())
            .spawn(move || {
                loop {
                    let request = {
                        let (lock, wake) = &*work;
                        let mut p = lock.lock().unwrap();
                        while p.request.is_none() && !p.closed {
                            p = wake.wait(p).unwrap();
                        }
                        if p.closed {
                            break;
                        }
                        p.request.take().unwrap()
                    };
                    if request.stop.is_cancelled() {
                        continue;
                    }
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        (request.run)(&request.tx, &request.stop)
                    }))
                    .unwrap_or_else(|panic| {
                        let reason = panic
                            .downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| panic.downcast_ref::<&str>().copied())
                            .unwrap_or("non-string panic payload");
                        Err(read_error(format!("decode coordinator panicked: {reason}")))
                    });
                    let _ = request.tx.send(result.map(|()| None));
                }
            })
            .map_err(|e| read_error(format!("spawn decode coordinator: {e}")))?;
        Ok((Self { rx, stop, pending }, worker))
    }

    pub(crate) fn receive(&self) -> Message<T> {
        self.rx.recv().map_err(|_| disconnected())?
    }

    pub(crate) fn try_receive(&self) -> Result<Message<T>, MpscTryRecv> {
        self.rx.try_recv()
    }

    #[cfg(test)]
    pub(crate) fn from_receiver(rx: MpscReceiver<Message<T>>) -> Self {
        Self {
            rx,
            stop: Cancel::new(),
            pending: Arc::new((
                Mutex::new(Pending {
                    request: None,
                    closed: false,
                }),
                Condvar::new(),
            )),
        }
    }

    fn request(
        run: impl FnOnce(&SyncSender<Message<T>>, &Cancel) -> Result<(), SourceError> + Send + 'static,
    ) -> (Request<T>, MpscReceiver<Message<T>>) {
        let (tx, rx) = sync_channel(4);
        (
            Request {
                run: Box::new(run),
                tx,
                stop: Cancel::new(),
            },
            rx,
        )
    }

    pub(crate) fn replace(
        &mut self,
        run: impl FnOnce(&SyncSender<Message<T>>, &Cancel) -> Result<(), SourceError> + Send + 'static,
    ) {
        let (request, rx) = Self::request(run);
        let (lock, wake) = &*self.pending;
        let mut p = lock.lock().unwrap();
        self.rx = rx;
        self.stop.cancel();
        self.stop = request.stop.clone();
        p.request = Some(request);
        wake.notify_one();
    }
}

impl<T> Drop for Restartable<T> {
    fn drop(&mut self) {
        self.stop.cancel();
        let (lock, wake) = &*self.pending;
        let mut p = lock.lock().unwrap();
        p.closed = true;
        p.request = None;
        wake.notify_one();
    }
}

/// Owns the generation's per-camera rendezvous queues and workers on the coordinator.
pub(crate) struct Cameras<T> {
    receivers: Vec<Receiver<Message<Option<T>>>>,
    workers: Vec<JoinHandle<()>>,
    stop: Cancel,
}

impl<T: Send + 'static> Cameras<T> {
    pub(crate) fn new(stop: &Cancel) -> Self {
        Self {
            receivers: Vec::new(),
            workers: Vec::new(),
            stop: stop.clone(),
        }
    }

    pub(crate) fn spawn<E: std::fmt::Display>(
        &mut self,
        camera: usize,
        run: impl FnOnce(&Sender<Message<Option<T>>>, &Cancel) -> Result<(), E> + Send + 'static,
    ) -> Result<(), SourceError> {
        let (tx, rx) = bounded(0);
        let stop = self.stop.clone();
        let worker = std::thread::Builder::new()
            .name(format!("decode_cam{camera}"))
            .spawn(move || {
                if stop.is_cancelled() {
                    return;
                }
                let terminal = run(&tx, &stop)
                    .map(|()| None)
                    .map_err(|e| read_error(format!("camera {camera}: {e}")));
                let _ = tx.send(terminal);
            })
            .map_err(|e| read_error(format!("spawn camera {camera}: {e}")))?;
        self.receivers.push(rx);
        self.workers.push(worker);
        Ok(())
    }

    pub(crate) fn collect<F>(
        &self,
        mut discard: u64,
        tx: &SyncSender<Message<F>>,
        assemble: impl Fn(Option<Vec<T>>) -> F,
    ) -> Result<(), SourceError> {
        loop {
            let mut frames = Vec::with_capacity(if discard == 0 {
                self.receivers.len()
            } else {
                0
            });
            let mut eof = false;
            let mut skipped = 0usize;
            for input in &self.receivers {
                let msg = select_biased! {
                    recv(self.stop.signal) -> _ => return Ok(()),
                    recv(input) -> m => m.map_err(|_| disconnected())?,
                };
                match msg? {
                    None => eof = true,
                    Some(_) if discard != 0 => {}
                    Some(Some(frame)) => frames.push(frame),
                    Some(None) => skipped += 1,
                }
            }
            if eof {
                return Ok(());
            }
            if discard != 0 {
                discard -= 1;
            } else {
                let payload = if skipped == 0 {
                    Some(frames)
                } else if skipped == self.receivers.len() {
                    None
                } else {
                    return Err(read_error("camera did not stage the requested frame"));
                };
                if tx.send(Ok(Some(assemble(payload)))).is_err() {
                    return Ok(());
                }
            }
        }
    }
}

impl<T> Drop for Cameras<T> {
    fn drop(&mut self) {
        self.stop.cancel();
        self.receivers.clear();
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                log::error!("camera decode worker panicked during cleanup");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    #[test]
    fn restartable_coalesces_handles_panic_and_releases_full_queue() {
        let obsolete = Arc::new(AtomicUsize::new(0));
        let (st_tx, st_rx) = channel();
        let (rel_tx, rel_rx) = channel();
        let (cln_tx, cln_rx) = channel();
        let (mut stream, worker) = Restartable::new(move |_, stop| {
            st_tx.send(stop.clone()).unwrap();
            rel_rx.recv().unwrap();
            cln_tx.send(()).unwrap();
            Ok(())
        })
        .unwrap();
        let stop = st_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        for _ in 0..50 {
            let o = obsolete.clone();
            stream.replace(move |_, _| {
                o.fetch_add(1, Ordering::Relaxed);
                Ok(())
            });
        }
        stream.replace(move |tx, _| {
            cln_rx.try_recv().expect("previous generation cleaned up");
            tx.send(Ok(Some(42u8))).unwrap();
            Ok(())
        });
        assert!(stop.is_cancelled());
        rel_tx.send(()).unwrap();
        assert_eq!(stream.receive().unwrap(), Some(42));
        assert_eq!(stream.receive().unwrap(), None);
        assert_eq!(obsolete.load(Ordering::Relaxed), 0);

        // Panic and errors are terminal per generation but allow restart; full queue unblocks on replace.
        stream.replace(|_, _| panic!("decoder panic"));
        assert!(
            stream
                .receive()
                .unwrap_err()
                .to_string()
                .contains("decoder panic")
        );
        stream.replace(|_, _| Err(disconnected()));
        assert!(stream.receive().is_err());
        let (full_tx, full_rx) = channel();
        stream.replace(move |tx, _| {
            for _ in 0..4 {
                tx.send(Ok(Some(1))).unwrap();
            }
            full_tx.send(()).unwrap();
            let _ = tx.send(Ok(Some(2)));
            Ok(())
        });
        full_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        stream.replace(|tx, _| {
            tx.send(Ok(Some(3))).unwrap();
            Ok(())
        });
        assert_eq!(
            stream
                .rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap(),
            Some(3)
        );
        drop(stream);
        worker.join().unwrap();
    }

    #[test]
    fn cameras_error_wins_over_eof_and_cancel_disconnects_children() {
        for failed in 0..3 {
            let (stream, worker) = Restartable::new(move |tx, stop| {
                let mut cams = Cameras::<u8>::new(stop);
                for c in 0..3 {
                    cams.spawn(c, move |tx, _| {
                        tx.send(Ok(Some(None))).unwrap();
                        if c == failed {
                            Err("broken input")
                        } else {
                            Ok(())
                        }
                    })?;
                }
                cams.collect(1, tx, |f| f)
            })
            .unwrap();
            assert!(
                stream
                    .receive()
                    .unwrap_err()
                    .to_string()
                    .contains("broken input")
            );
            drop(stream);
            worker.join().unwrap();
        }

        struct Frame(std::sync::mpsc::Sender<()>);
        impl Drop for Frame {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }
        let t = Duration::from_secs(5);
        let (
            (sent, entered),
            (dropped, released),
            (bp_rel, disc),
            (full, bp),
            (fin, wait),
            (st, waiting),
        ) = (
            channel(),
            channel(),
            channel(),
            channel(),
            channel(),
            channel(),
        );
        let (mut stream, worker) = Restartable::new(move |tx, stop| {
            let mut cams = Cameras::new(stop);
            cams.spawn(0, move |tx, _| -> Result<(), SourceError> {
                tx.send(Ok(Some(Some(Frame(dropped))))).unwrap();
                sent.send(()).unwrap();
                Ok(())
            })?;
            cams.spawn(1, move |_, stop| -> Result<(), SourceError> {
                st.send(()).unwrap();
                assert!(stop.signal.recv().is_err());
                wait.recv_timeout(t).unwrap();
                Ok(())
            })?;
            cams.spawn(2, move |tx, _| -> Result<(), SourceError> {
                full.send(()).unwrap();
                assert!(tx.send(Ok(Some(None))).is_err());
                bp_rel.send(()).unwrap();
                Ok(())
            })?;
            cams.collect(0, tx, |f| f)
        })
        .unwrap();
        for rx in [entered, bp, waiting] {
            rx.recv_timeout(t).unwrap();
        }
        stream.replace(|tx, _| {
            tx.send(Ok(Some(Some(Vec::new())))).unwrap();
            Ok(())
        });
        released.recv_timeout(t).unwrap();
        disc.recv_timeout(t).unwrap();
        assert!(matches!(stream.try_receive(), Err(MpscTryRecv::Empty)));
        fin.send(()).unwrap();
        assert!(stream.receive().unwrap().unwrap().unwrap().is_empty());
        drop(stream);
        worker.join().unwrap();
    }
}
