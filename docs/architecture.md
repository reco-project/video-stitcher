# Architecture

Reco turns two overlapping camera feeds (or a pre-stitched panorama) into a smooth, auto-tracked sports video or live stream.

## Pipeline

1. **Ingest** — Reads single or chained video files, RTSP streams, or live cameras (GStreamer, Jetson NVMM, Raspberry Pi libcamera). Where supported, hardware decoders hand frames straight to the GPU without a CPU copy.
2. **Calibrate** — Aligns the camera pair using the Kannala-Brandt (KB4) fisheye model, direct pixel alignment, and a held-out confirmation check, plus IMU or audio timing sync.
3. **Stitch** — Projects source feeds onto the gravity-leveled unit sphere S² (`CameraRig` with SO(3) KB4 optics + weighted angular Voronoi blending, or pre-stitched `Panini`/`Equirectangular`/`Cylinder` surfaces) and renders to any `SphericalMap` (`Perspective`, `Panini`, `Equirectangular`, `Cylinder`) on the GPU (`wgpu`: Vulkan, DX12, Metal, or OpenGL) with an `f64` CPU fallback that matches within 1–2 LSB.
4. **Track** — Runs optional YOLO detection and virtual-camera framing (`Field`, `Ball`, or `Sweep`) with lookahead buffering.
5. **Deliver** — Fans frames out to one or more outputs: local files (MP4, fragmented MP4, MOV, MKV, FLV) and an optional live RTMP/RTMPS stream.

## Workspace Crates

Dependencies flow strictly downward from consumers to the core engine. Every crate except `reco-gui` supports GPU acceleration when available and can also build and run without `wgpu` on CPU-only machines.

| Crate | Requires GPU | Role |
| --- | --- | --- |
| `reco-core` | No | Lens optics, projections, GPU/CPU stitching, pose control, lookahead memory budgets, GPU interop |
| `reco-io` | No | FFmpeg decode/encode, encoder catalog, 10-bit HDR, audio sync, RTMP, live sources |
| `reco-calibrate` | No | Direct stereo alignment, confirmation gate, IMU and audio clip sync |
| `reco-detect` | No | Multi-backend YOLO inference and preprocessing |
| `reco-autocam` | No | Virtual camera tracking modes and field ROI filtering |
| `reco-cli` | No | Command-line tool for batch stitching, calibration, preview, and capture |
| `reco-gui` | Yes | Slint desktop app with live preview, calibration, ROI editor, export, and RTMP |

Minimum supported Rust version is **1.92**. Prebuilt release bundles ship FFmpeg **9.0.2** and ONNX Runtime **1.24.4** (Linux glibc ≤ 2.39).

## Key System Boundaries

- **Calibration format** — Strict Schema v3 validation rejects unknown fields and oversized dimensions before opening media. Fixed `SphericalMap` (`Panini` / `Equirectangular` / `Cylinder`) exports render full-field output without virtual-camera coverage clamping or auto-panning.
- **Rotation** — Both batch exports and interactive preview support all 90° camera-mount rotations (`0°`, `90°`, `180°`, `270°`) through unified `VideoSampling` shader orientation.
- **Memory safety** — Buffered lookahead computes strict budgets against discrete VRAM, Apple Silicon unified memory, and Linux cgroup limits, failing cleanly instead of running out of memory.
- **Color & encoding** — Nonlinear color passthrough and hardware-first encoding; see [Encoding & Color](./encoding.md).
- **Zero-copy decode** — Platform- and source-specific GPU import; see [Performance](./performance.md#zero-copy-decode).

## CLI vs Desktop GUI

Both apps share the same `StitchSession` pipeline for batch exports, interactive preview, and quick recording, as well as the same encoding and calibration engine. Key differences:

| Area | CLI (`reco-cli`) | Desktop GUI (`reco-gui`) |
| --- | --- | --- |
| Requires GPU | No (CPU fallback available) | Yes |
| Calibration | Headless command | Interactive lens database, sliders, and review |
| Field ROI | From calibration file | Interactive polygon editor |
| Live capture | Feature-gated camera/libcamera commands | Video files and RTSP streams |
| Preview recording | 8-bit NV12 | 8-bit NV12 |

## Platform & CI Verification

Pull-request CI runs automated tests on **Linux x86-64** (default, CPU-only, software Vulkan via lavapipe, NCNN under valgrind, and FFmpeg SDK relocation). Windows, macOS, Linux ARM64, and Android are compile-checked in PR CI, while physical GPU decode and hardware inference paths are verified on real hardware.
