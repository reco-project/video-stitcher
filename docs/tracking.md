# AI Tracking

Reco can automatically frame and follow the match inside the stitched panorama, or sweep the field deterministically without an AI model.

## Tracking Modes

- **Field** — Tracks the main group of players with smooth ball-weighted framing and lookahead lead. Includes `broadcast`, `action`, and `frame_all` presets.
- **Ball** — Follows the ball directly while using player positions to reject distant false detections.
- **Sweep** — Smooth deterministic pan across the field at source frame rate; requires no model or detector.

## Field ROI & Frame Deduplication

- **Field ROI** — Restricts detections to a user-defined four-corner field region so sidelines, crowds, and adjacent fields are ignored (covered by `crates/reco-autocam/tests/roi_filter.rs`).
- **Capture identity** — When the source supplies per-camera capture timestamps (`CaptureTiming`), already-analyzed frames are not re-inferred on reuse (failed inference may be retried), and stale observations expire automatically when the source declares a `max_age_us` age bound (`crates/reco-core/src/core/pose.rs`, `crates/reco-core/src/session/tests/capture_identity.rs`).

## Detection Backends

Reco supports multiple inference runtimes depending on platform and build features. Inspect the compiled backends and registered ONNX Runtime execution providers on any machine with `reco info --json`.

<!-- generated:detectors -->
