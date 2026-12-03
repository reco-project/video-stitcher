# AI Tracking

Reco can automatically frame and follow the match inside the stitched panorama, or sweep the field deterministically without an AI model.

## Tracking Modes

- **Field** — Tracks the main group of players with smooth ball-weighted framing and lookahead lead. Includes `broadcast`, `action`, and `frame_all` presets.
- **Ball** — Follows the ball directly while using player positions to reject distant false detections.
- **Sweep** — Smooth deterministic pan across the field at source frame rate; requires no model or detector.

## Field ROI & Frame Deduplication

- **Field ROI** — Restricts detections to a user-defined polygon around the pitch so sidelines, crowds, and adjacent fields are ignored.
- **Capture identity** — Reused frames are only inferred once, and stale detections expire automatically based on source frame age.

## Detection Backends

Reco supports multiple inference runtimes depending on platform and build features. Inspect the compiled backends and registered ONNX Runtime execution providers on any machine with `reco info --json`.

<!-- generated:detectors -->
