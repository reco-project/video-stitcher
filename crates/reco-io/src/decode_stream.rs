//! Bounded decode streams with explicit completion and failure.

use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded, select_biased};
use reco_core::source::SourceError;

mod restart;
pub(crate) use restart::Restartable;

pub(crate) type Message<T> = Result<Option<T>, SourceError>;

/// A generation-wide signal. Disconnecting the sole sender wakes every waiter.
#[derive(Clone)]
pub(crate) struct Cancel {
    sender: Arc<Mutex<Option<Sender<()>>>>,
    pub(crate) signal: Receiver<()>,
}

impl Cancel {
    fn new() -> Self {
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

/// Owns the generation's camera queues and workers on the coordinator.
pub(crate) struct Cameras<T> {
    // Before the target, workers send a marker in place of staging a frame.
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
        // A rendezvous keeps staged native images out of child queues.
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
                    .map_err(|error| read_error(format!("camera {camera}: {error}")));
                let _ = tx.send(terminal);
            })
            .map_err(|error| read_error(format!("spawn camera {camera}: {error}")))?;
        self.receivers.push(rx);
        self.workers.push(worker);
        Ok(())
    }

    pub(crate) fn collect<F>(
        &self,
        mut discard: u64,
        tx: &SyncSender<Message<F>>,
        assemble: impl Fn(Vec<T>) -> F,
    ) -> Result<(), SourceError> {
        loop {
            let mut frames = Vec::with_capacity(if discard == 0 {
                self.receivers.len()
            } else {
                0
            });
            let mut eof = false;
            for input in &self.receivers {
                let message = select_biased! {
                    recv(self.stop.signal) -> _ => return Ok(()),
                    recv(input) -> message => message.map_err(|_| disconnected())?,
                };
                match message? {
                    None => eof = true,
                    Some(_) if discard != 0 => {}
                    Some(Some(frame)) => frames.push(frame),
                    Some(None) => {
                        return Err(read_error("camera did not stage the requested frame"));
                    }
                }
            }
            // A camera's error at this boundary wins over EOF, regardless of order.
            if eof {
                return Ok(());
            }
            if discard != 0 {
                discard -= 1;
            } else if tx.send(Ok(Some(assemble(frames)))).is_err() {
                return Ok(());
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
    use std::sync::mpsc::channel;
    use std::time::Duration;

    #[test]
    fn collection_preserves_other_camera_failure_at_eof_in_either_order() {
        for failed in 0..3 {
            let (stream, worker) = Restartable::new(move |tx, stop| {
                let mut cameras = Cameras::<u8>::new(stop);
                for camera in 0..3 {
                    cameras.spawn(camera, move |tx, _| {
                        tx.send(Ok(Some(None))).unwrap();
                        if camera == failed {
                            Err("broken input")
                        } else {
                            Ok(())
                        }
                    })?;
                }
                cameras.collect(1, tx, |frames| frames)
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
    }

    #[test]
    fn replacement_cancels_partial_set_and_disconnects_every_child_before_join() {
        struct Frame(std::sync::mpsc::Sender<()>);
        impl Drop for Frame {
            fn drop(&mut self) {
                let _ = self.0.send(());
            }
        }
        let timeout = Duration::from_secs(5);
        let (sent, entered) = channel();
        let (dropped, released) = channel();
        let (backpressure_released, disconnected) = channel();
        let (full, backpressured) = channel();
        let (finish, wait) = channel();
        let (started, waiting) = channel();
        let (mut stream, worker) = Restartable::new(move |tx, stop| {
            let mut cameras = Cameras::new(stop);
            cameras.spawn(0, move |tx, _| -> Result<(), SourceError> {
                tx.send(Ok(Some(Some(Frame(dropped))))).ok().unwrap();
                // A successful rendezvous certifies that the collector holds the frame.
                sent.send(()).unwrap();
                Ok(())
            })?;
            cameras.spawn(1, move |_, stop| -> Result<(), SourceError> {
                started.send(()).unwrap();
                assert!(stop.signal.recv().is_err());
                wait.recv_timeout(timeout).unwrap();
                Ok(())
            })?;
            cameras.spawn(2, move |tx, _| -> Result<(), SourceError> {
                full.send(()).unwrap();
                assert!(tx.send(Ok(Some(None))).is_err());
                backpressure_released.send(()).unwrap();
                Ok(())
            })?;
            cameras.collect(0, tx, |frames| frames)
        })
        .unwrap();
        entered.recv_timeout(timeout).unwrap();
        backpressured.recv_timeout(timeout).unwrap();
        waiting.recv_timeout(timeout).unwrap();
        stream.replace(|tx, _| {
            tx.send(Ok(Some(Vec::new()))).unwrap();
            Ok(())
        });
        released.recv_timeout(timeout).unwrap();
        disconnected.recv_timeout(timeout).unwrap();
        assert!(matches!(
            stream.try_receive(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        finish.send(()).unwrap();
        assert!(stream.receive().unwrap().unwrap().is_empty());
        drop(stream);
        worker.join().unwrap();
    }
}
