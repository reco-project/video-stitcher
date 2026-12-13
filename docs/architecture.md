# Architecture

Reco turns two overlapping camera feeds (or a pre-stitched panorama) into a smooth, auto-tracked sports video or live stream.

## Pipeline

1. **Ingest** — Reads single or chained video files, RTSP streams, or live cameras (GStreamer, Jetson NVMM). Where supported, hardware decoders hand frames straight to the GPU without a CPU copy.
2. **Calibrate** — Aligns the camera pair using the Kannala-Brandt (KB4) fisheye model, direct pixel alignment, and a held-out confirmation check, plus IMU or audio timing sync.
3. **Stitch** — Projects source feeds onto the gravity-leveled unit sphere S² (`CameraRig` with SO(3) KB4 optics + weighted angular Voronoi blending, or pre-stitched `Panini`/`Equirectangular`/`Cylinder` surfaces) and renders to any `SphericalMap` (`Perspective`, `Panini`, `Equirectangular`, `Cylinder`) on the GPU (`wgpu`: Vulkan, DX12, Metal, or OpenGL) with an `f64` CPU fallback checked against the GPU renderer by the agreement tests in `crates/reco-core/src/stitch/mod.rs` (run on software Vulkan lavapipe in `.github/workflows/rust-extended.yml` `test-gpu`).
4. **Track** — Runs optional YOLO detection and virtual-camera framing (`Field`, `Ball`, or `Sweep`) with lookahead buffering.
5. **Deliver** — Fans frames out to one or more outputs: local files (MP4, fragmented MP4, MOV, MKV, FLV) and an optional live RTMP/RTMPS stream.

## Workspace Crates

Dependencies flow strictly downward from consumers to the core engine and hardware interop layer. Every crate except `reco-gui` can run on CPU-only machines without a GPU; `reco-interop`, `reco-core`, `reco-io`, and `reco-autocam` can also build entirely without `wgpu` (`--no-default-features`), enforced by `test-cpu-boundaries` in `.github/workflows/rust-extended.yml`.

| Crate | Requires GPU at runtime | Role |
| --- | --- | --- |
| `reco-interop` | No | `GpuContext`, native surface handles, and platform zero-copy FFI (CUDA, Vulkan, DMA-BUF, Metal, D3D11) |
| `reco-core` | No | Lens optics, projections, GPU/CPU stitching, pose control, lookahead memory budgets |
| `reco-io` | No | FFmpeg decode/encode, encoder catalog, 10-bit HDR, audio sync, RTMP, live sources |
| `reco-calibrate` | No | Direct stereo alignment, confirmation gate, audio and IMU clip sync |
| `reco-detect` | No | Multi-backend YOLO inference and preprocessing |
| `reco-autocam` | No | Virtual camera tracking modes and field ROI filtering |
| `reco-cli` | No | Command-line tool for batch stitching, calibration, preview, and capture |
| `reco-gui` | Yes | Slint desktop app with live preview, calibration, ROI editor, export, and RTMP |

Minimum supported Rust version is **1.92** (enforced by `rust-toolchain.toml` and the `msrv` job in `.github/workflows/rust-extended.yml`). Prebuilt release bundles (`.github/workflows/release.yml`) ship pinned FFmpeg **9.0.2** on Linux x86-64 (glibc ≤ 2.39, with CPU ONNX Runtime **1.24.4**) and Windows x86-64 (with DirectML ONNX Runtime **1.24.4** / DirectML **1.15.4**); macOS archives bundle ONNX Runtime **1.24.4** against Homebrew FFmpeg, and Linux ARM64 archives use system Ubuntu 24.04 FFmpeg.

## Key System Boundaries

- **Calibration format** — Strict Schema v3 validation (`Calibration::validate` in `crates/reco-core/src/calibration.rs`) rejects unknown fields and oversized dimensions before opening media. Fixed `SphericalMap` (`Panini` / `Equirectangular` / `Cylinder`) exports render full-field output without virtual-camera coverage clamping or auto-panning.
- **Rotation** — Both batch exports and interactive preview support all 90° camera-mount rotations (`0°`, `90°`, `180°`, `270°`) through unified `VideoSampling` shader orientation (`crates/reco-core/src/shaders/video_sampling.wgsl`).
- **Memory safety** — Buffered lookahead computes retained-image budgets (`crates/reco-core/src/lookahead.rs`, `crates/reco-io/src/lookahead.rs`) against discrete VRAM, Apple Silicon unified memory + Metal working-set headroom, and host/Linux cgroup RAM limits (native paths fall back to allocation-time OOM handling when a VRAM query is unavailable; total process memory and driver overhead are outside the retained-image allowance).
- **Color & encoding** — Nonlinear color passthrough and hardware-first encoding; see [Encoding & Color](./encoding.md).
- **Zero-copy decode** — Platform- and source-specific GPU import; see [Performance](./performance.md#zero-copy-decode).

## CLI vs Desktop GUI

Both apps share the same `StitchSession` pipeline for batch exports, interactive preview, and quick recording, as well as the same encoding and calibration engine. Key differences:

| Area | CLI (`reco-cli`) | Desktop GUI (`reco-gui`) |
| --- | --- | --- |
| Requires GPU | No (CPU fallback available) | Yes |
| Calibration | Headless command | Interactive lens database, sliders, and review |
| Field ROI | From calibration file | Interactive polygon editor |
| Live capture | Feature-gated `camera` command (`gstreamer`) | Video files and RTSP streams |
| Preview recording | 8-bit NV12 | 8-bit NV12 |

## Platform & CI Verification

- **Stage 1 gate (`.github/workflows/rust.yml`)** — Runs on pushes and PRs to `main` and `dev` (and `workflow_dispatch`) on **Linux x86-64**: `check` (`cargo fmt` and default-feature `clippy -D warnings`), `test` (on pushes, runs downstream workspace tests and builds `reco-core` tests with `--no-run`; on PRs targeting `dev`, skips untouched `reco-core`; on PRs to `main`, `workflow_dispatch`, or PRs touching `reco-core`, runs full workspace tests), `secrets` (`gitleaks`), plus path-filtered `deny` (`cargo-deny`), fast CUDA/TensorRT inference checks (`inference-fast`), and pinned FFmpeg SDK + Linux relocation (`ffmpeg-sdk`).
- **Stage 2 extended matrix (`.github/workflows/rust-extended.yml`)** — Runs on pushes to `dev`/`main`, PRs targeting `main`, `workflow_dispatch`, and PRs labeled `ci-full`: `feature-matrix-lint` clippy across selected feature lanes, software-Vulkan lavapipe GPU tests (`test-gpu`), wgpu-free/CPU-only tests and dependency-graph boundary checks (`test-cpu-boundaries`), profiling tests (`test-profiling`), `RUSTDOCFLAGS="-D warnings"` rustdoc (`doc`), benchmark compile (`bench-build`), and cross-platform compile checks for macOS, Windows x64/ARM64, Linux ARM64, and Android `aarch64`.
- **Stage 3 scheduled/release checks (`.github/workflows/rust-extended.yml`)** — Runs nightly, on `workflow_dispatch`, on pushes/PRs to `main`, and on `ci-full` PRs: MSRV 1.92 check (`msrv`), NCNN CPU build and Valgrind tests (`gpu-backends`), and `cargo-audit` (`audit`).
- Hosted CI runners have no physical GPU; physical GPU decode, hardware encoding, and hardware inference paths are not covered by hosted CI and require separate hardware validation.
