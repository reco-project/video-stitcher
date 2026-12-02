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

Reco supports multiple inference runtimes depending on platform and build features:

| Backend | Platforms | Input | Notes |
| --- | --- | --- | --- |
| ONNX Runtime (CPU) | Linux, macOS, Windows | Host | Default fallback, CI-verified |
| wgpu Preprocess + ORT | Cross-platform GPU | GPU / Host | Handles 8/10-bit and rotation on GPU |
| ONNX Runtime (CUDA / DirectML) | Linux (NVIDIA), Windows | GPU | Fused GPU preprocessing on Linux CUDA |
| TensorRT (`tensorrt-native`) | Linux NVIDIA, Jetson | CUDA / NVMM | Zero-copy inference on Jetson and Linux GPUs |
| CoreML / Metal | macOS | CVPixelBuffer / Metal | Supports `.mlmodelc` and `.onnx` models |
| NCNN | Linux, ARM, Raspberry Pi, Android | Host CPU | Lightweight CPU backend (640 px models) |
