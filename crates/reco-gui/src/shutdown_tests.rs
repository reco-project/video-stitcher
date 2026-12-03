//! Worker ownership at application shutdown.

use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::projection::Cylinder;
use reco_core::render::viewport::ViewportSize;
use reco_core::session::{SinkOptions, StitchSession};
use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
use reco_core::stitch::{CpuExecutor, Executor};

use super::*;

struct FinishProbeSink {
    finished: Arc<AtomicBool>,
}

impl OutputSink for FinishProbeSink {
    fn name(&self) -> &str {
        "finish-probe"
    }

    fn wants(&self) -> SinkInput {
        SinkInput::CpuBytes(PixelFormat::Nv12)
    }

    fn consume(&mut self, _frame: OutputFrame<'_>) -> Result<(), SinkError> {
        Ok(())
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        self.finished.store(true, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn application_drop_cancels_export_and_drains_recording() {
    let mut state = AppState::new(crate::settings::GuiSettings::default());
    let cancelled = state.export_interrupted.clone();
    let exported = Arc::new(AtomicBool::new(false));
    let finished = exported.clone();
    state.export_thread = Some(std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cancelled.load(Ordering::Relaxed) {
            assert!(Instant::now() < deadline, "export was not cancelled");
            std::thread::yield_now();
        }
        finished.store(true, Ordering::Relaxed);
    }));

    let cal = Calibration::new(
        vec![Lens::flat(64, 48)],
        Cylinder::default(),
        Framing {
            axis_offset: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    );
    let cpu = CpuExecutor::new(
        cal,
        ViewportSize {
            width: 64,
            height: 48,
        },
        vec![(64, 48)],
        false,
    )
    .unwrap();
    let mut session = StitchSession::with_executor(Executor::Cpu(Box::new(cpu))).unwrap();
    let recorded = Arc::new(AtomicBool::new(false));
    session
        .add_sink(
            Box::new(FinishProbeSink {
                finished: recorded.clone(),
            }),
            SinkOptions::threaded(2),
        )
        .unwrap();
    state.bridge = Some(PreviewBridge::for_test_session(session, 64, 48));
    state.recording_path = Some(PathBuf::from("test-recording.mp4"));
    state.recording_clock = Some(RecordingClock::start());

    drop(state);
    assert!(exported.load(Ordering::Relaxed));
    assert!(recorded.load(Ordering::Relaxed));
}
