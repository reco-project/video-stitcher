//! Source terminal-state and polling tests.

use super::*;

#[test]
fn segment_counts_form_the_same_total_and_keep_unknowns_unknown() {
    let counts = vec![Some(vec![10, 30, 20]), Some(vec![40, 30])];
    assert_eq!(frame_set_count(&counts, 0), Some(60));
    assert_eq!(frame_set_count(&counts, 20), Some(50));
    assert_eq!(frame_set_count(&counts, -20), Some(40));
    assert_eq!(frame_set_count(&[Some(vec![10]), None], 0), None);
    assert_eq!(frame_set_count(&[Some(vec![u64::MAX, 1])], 0), None);
    assert_eq!(frame_set_count(&[], 0), None);
}

#[test]
fn recording_metadata_is_cached_and_unknown_inputs_are_not_invented() {
    let mut source = source(vec![]);
    source.probe.counts = vec![Some(vec![100, 300, 200]), None];
    assert_eq!(
        source.segment_frame_counts(0),
        Some([100, 300, 200].as_slice())
    );
    assert_eq!(source.segment_frame_counts(1), None);
    assert_eq!(source.segment_frame_counts(2), None);
}
fn source(messages: Vec<Message<SourceFrame>>) -> FileSource {
    let (tx, rx) = std::sync::mpsc::sync_channel(messages.len());
    for message in messages {
        tx.send(message).unwrap();
    }
    let mut source = FileSource::new(
        &[],
        0,
        Probe {
            info: SourceInfo {
                camera_sizes: vec![(2, 2); 2],
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: None,
            },
            backend: DecodeBackend::Software,
            full_range: false,
            matrix: Default::default(),
            color: Default::default(),
            #[cfg(feature = "gpu")]
            pixel_format: reco_core::render::renderer::GpuPixelFormat::Nv12,
            #[cfg(feature = "gpu")]
            native_eligible: false,
            rotations: vec![0],
            counts: vec![],
        },
        Backend::Host {
            software_decode: true,
        },
    );
    source.stream = Some(Restartable::from_receiver(rx));
    source
}

fn failure() -> Message<SourceFrame> {
    Err(SourceError::Read {
        reason: "decode failed".into(),
    })
}

fn frame() -> Message<SourceFrame> {
    Ok(Some(SourceFrame::untimed(
        reco_core::source::FrameSet::Yuv420p(vec![]),
    )))
}

#[test]
fn blocking_and_polling_reads_propagate_worker_failure() {
    for polling in [true, false] {
        let mut source = source(vec![frame(), failure()]);
        assert!(source.next_frame().unwrap().is_some());
        let error = if polling {
            source.try_next_frame()
        } else {
            source.next_frame()
        };
        assert!(error.err().unwrap().to_string().contains("decode failed"));
        assert!(
            source
                .next_frame()
                .err()
                .unwrap()
                .to_string()
                .contains("decode failed")
        );
        assert!(
            source
                .try_next_frame()
                .err()
                .unwrap()
                .to_string()
                .contains("decode failed")
        );
        assert!(!source.is_exhausted());
        assert_eq!(source.current_frame, 1);
    }
}

#[test]
fn forward_seek_does_not_swallow_a_worker_failure() {
    let mut source = source(vec![frame(), failure()]);
    source.seek(2).unwrap();
    assert_eq!(source.current_frame, 0, "request must not consume frames");
    assert!(
        source
            .next_frame()
            .err()
            .unwrap()
            .to_string()
            .contains("decode failed")
    );
    assert_eq!(source.current_frame, 1);
    assert!(!source.is_exhausted());
}

#[test]
fn forward_seek_polling_is_bounded_and_newer_targets_replace_the_old_one() {
    let mut source = source((0..12).map(|_| frame()).collect());
    source.seek(9).unwrap();
    assert!(source.try_next_frame().unwrap().is_none());
    assert_eq!(source.current_frame, 1);
    assert!(!source.is_exhausted());
    source.seek(2).unwrap();
    assert!(source.try_next_frame().unwrap().is_none());
    assert!(source.try_next_frame().unwrap().is_some());
    assert_eq!(source.current_frame, 3);
    assert!(source.next_frame().unwrap().is_some());
    assert_eq!(source.current_frame, 4);
}

#[test]
fn forward_seek_preserves_eof_and_errors_in_both_read_modes() {
    for polling in [false, true] {
        for failed in [false, true] {
            let terminal = if failed { failure() } else { Ok(None) };
            let mut source = source(vec![frame(), terminal]);
            source.seek(3).unwrap();
            let result = if polling {
                assert!(source.try_next_frame().unwrap().is_none());
                assert!(!source.is_exhausted());
                source.try_next_frame()
            } else {
                source.next_frame()
            };
            assert_eq!(result.is_err(), failed);
            assert_eq!(source.is_exhausted(), !failed);
            assert_eq!(source.current_frame, 1);
            if !failed {
                assert!(result.unwrap().is_none());
            }
        }
    }
}

#[test]
fn unexpected_worker_disconnect_is_not_completion() {
    for polling in [true, false] {
        let mut source = source(vec![]);
        let result = if polling {
            source.try_next_frame()
        } else {
            source.next_frame()
        };
        assert!(result.err().unwrap().to_string().contains("disconnected"));
        assert!(!source.is_exhausted());
    }
}
