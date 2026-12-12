//! Panner that reads precomputed viewport positions from a CSV file.
//!
//! CSV format: `frame,yaw,pitch,fov` (header line, radians).

use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use reco_core::detect::panner::{PanContext, Panner};
use reco_core::detect::tracker::WorldState;
use reco_core::geometry::WorldPose;

/// Replays precomputed poses from a CSV file.
pub struct FilePanner {
    poses: HashMap<u64, WorldPose>,
    last: WorldPose,
}

impl FilePanner {
    pub fn from_csv(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(path)?;
        let reader = std::io::BufReader::new(file);
        let mut poses = HashMap::new();
        let mut last_fov = WorldPose::default().fov_degrees;

        for (i, line) in reader.lines().enumerate() {
            let line = line?;
            if i == 0 || line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            if cols.len() < 3 {
                continue;
            }
            let frame: u64 = cols[0].trim().parse()?;
            let yaw: f32 = cols[1].trim().parse()?;
            let pitch: f32 = cols[2].trim().parse()?;
            // Rows without an fov column hold the previous row's zoom,
            // mirroring how FieldPanner holds fov on ball-only frames.
            if let Some(fov) = cols.get(3).and_then(|s| s.trim().parse().ok()) {
                last_fov = fov;
            }
            poses.insert(
                frame,
                WorldPose {
                    yaw,
                    pitch,
                    fov_degrees: last_fov,
                },
            );
        }

        log::info!(
            "FilePanner: loaded {} poses from {}",
            poses.len(),
            path.display()
        );
        Ok(Self {
            poses,
            last: WorldPose::default(),
        })
    }
}

impl Panner for FilePanner {
    fn decide(&mut self, _world: &WorldState, ctx: &PanContext<'_>) -> WorldPose {
        if let Some(&pose) = self.poses.get(&ctx.frame_index) {
            self.last = pose;
        }
        self.last
    }

    fn reset(&mut self) {
        let Self { poses: _, last } = self;
        *last = WorldPose::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::projection::Cylinder;

    #[test]
    fn reset_clears_held_pose_and_preserves_schedule() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("poses.csv");
        std::fs::write(
            &path,
            "frame,yaw,pitch,fov\n0,0.4,-0.1,45.0\n2,-0.3,0.05,50.0\n",
        )
        .unwrap();

        let cal = Calibration::new(
            vec![Lens::flat(64, 36)],
            Cylinder::default(),
            Framing::default(),
        );
        let ctx = |frame_index| PanContext {
            frame_index,
            timestamp_ms: frame_index as f64 * 33.3,
            previous_pose: WorldPose::default(),
            calibration: &cal,
        };

        let mut panner = FilePanner::from_csv(&path).unwrap();
        let first = panner.decide(&WorldState::default(), &ctx(0));
        assert!((first.yaw - 0.4).abs() < 1e-6);

        panner.reset();
        // Missing frame falls back to default rather than stale pre-reset pose.
        assert_eq!(
            panner.decide(&WorldState::default(), &ctx(1)),
            WorldPose::default()
        );
        // Loaded schedule remains intact.
        let scheduled = panner.decide(&WorldState::default(), &ctx(2));
        assert!((scheduled.yaw + 0.3).abs() < 1e-6);
        assert!((scheduled.fov_degrees - 50.0).abs() < 1e-6);
    }
}
