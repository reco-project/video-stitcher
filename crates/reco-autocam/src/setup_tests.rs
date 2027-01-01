//! Selected detector metadata drives one tracking and ROI policy.

use super::*;
use reco_core::calibration::{Calibration, FieldCorners, Framing, Lens};
use reco_core::detect::detector::{Detection, Detector, DetectorError, DetectorFrame};
use reco_core::projection::{Cylinder, SourcePoint};
use reco_core::render::viewport::ViewportSize;
use reco_core::stitch::{CpuExecutor, Executor};

struct Labeled(Vec<String>);

impl Detector for Labeled {
    fn name(&self) -> &'static str {
        "labeled-fixture"
    }
    fn class_names(&self) -> Option<&[String]> {
        Some(&self.0)
    }
    fn detect(
        &mut self,
        camera: usize,
        _: &DetectorFrame<'_>,
    ) -> Result<Vec<Detection>, DetectorError> {
        Ok([0, 1, 32]
            .into_iter()
            .map(|class_id| Detection {
                camera,
                class_id,
                confidence: 0.9,
                center_x: 0.5,
                center_y: 0.7,
                width: 0.1,
                height: 0.4,
            })
            .collect())
    }
}

fn cpu_session(cal: Calibration) -> reco_core::Session {
    let sizes = vec![(16, 16); cal.projection.camera_count()];
    let exec = CpuExecutor::new(
        cal,
        ViewportSize {
            width: 16,
            height: 16,
        },
        sizes,
        false,
    )
    .unwrap();
    reco_core::Session::with_executor(Executor::Cpu(Box::new(exec)))
}

#[test]
fn loaded_detector_drives_tracking_and_roi_without_another_model_load() {
    let mut cal = Calibration::new(
        vec![Lens::flat(1920, 1080)],
        Cylinder::default(),
        Framing::default(),
    );
    cal.field_corners = Some(FieldCorners::new(
        [[0.4, 0.2], [0.6, 0.2], [0.6, 0.8], [0.4, 0.8]].map(|position| {
            reco_core::projection::RigPoint::Source(SourcePoint {
                camera: 0,
                position,
            })
        }),
    ));
    let frame = [(
        0,
        DetectorFrame::Rgba {
            data: &[0; 4],
            width: 1,
            height: 1,
        },
    )];

    for (names, ball, person, rejected) in [
        (vec!["ball", "person"], 0, Some(1), Some(1)),
        (vec!["person", "sports ball"], 1, Some(0), Some(0)),
        (vec!["ball"], 0, None, None),
        (vec!["other"], 32, None, None),
        (vec![], 32, None, Some(0)),
    ] {
        for mode in [TrackingMode::Field, TrackingMode::Ball] {
            let mut session = cpu_session(cal.clone());
            session.set_detection_interval(7);
            let names: Vec<_> = names.iter().map(|n| (*n).into()).collect();
            let config = AutocamConfig::new("nonexistent-model").with_tracking_mode(mode);
            attach_control(&mut session, &config, 30.0, Box::new(Labeled(names)));
            assert_eq!(session.detection_interval(), 1);
            assert!(session.detection_due(0));

            session.run_detection_frames(&frame, &[]).unwrap();
            let retained: Vec<u16> = session
                .last_detections()
                .iter()
                .map(|d| d.class_id)
                .collect();
            assert_eq!(
                retained,
                [0, 1, 32]
                    .into_iter()
                    .filter(|c| Some(*c) != rejected)
                    .collect::<Vec<_>>()
            );
            let world = session.update_trackers(0, 0.0);
            let expected_ball = (Some(ball) != rejected).then_some(ball);
            assert_eq!(world.ball.map(|b| b.class_id), expected_ball);
            let expected_players = if mode == TrackingMode::Field {
                person.filter(|p| Some(*p) != rejected)
            } else {
                None
            };
            assert_eq!(world.players.first().map(|p| p.class_id), expected_players);
        }
    }
}

#[test]
fn engine_sidecar_labels_are_consumed_through_the_detector() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("detector.labels");
    std::fs::write(&path, "ball\nperson\n").unwrap();
    let cal = Calibration::new(
        vec![Lens::flat(1920, 1080)],
        Cylinder::default(),
        Framing::default(),
    );
    let mut session = cpu_session(cal);
    attach_control(
        &mut session,
        &AutocamConfig::new("not-reopened.engine"),
        30.0,
        Box::new(Labeled(reco_detect::read_labels_file(&path))),
    );
    session
        .run_detection_frames(
            &[(
                0,
                DetectorFrame::Rgba {
                    data: &[0; 4],
                    width: 1,
                    height: 1,
                },
            )],
            &[],
        )
        .unwrap();
    let world = session.update_trackers(0, 0.0);
    assert_eq!(world.ball.map(|b| b.class_id), Some(0));
    assert_eq!(world.players.first().map(|p| p.class_id), Some(1));
}
