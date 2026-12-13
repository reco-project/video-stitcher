# reco-core

Calibrated panoramic rendering with CPU and GPU executors, shared pose resolution and session orchestration.

## Module structure

```
src/
  core/           - StitchCore push API (submit frames, preview)
  session/        - StitchSession pull API (sources, lookahead, preview recording, output sinks)
  render/         - GPU pipeline, shared image-plane views, CPU NV12 conversion, viewport dimensions
  gpu/            - Re-exported GpuContext, native frame importer, VRAM pool, NV12/P010 converter, YUV stack packer
  detect/         - Detection/tracking vocabulary (detector, filter, tracker, panner traits)
  geometry/       - World/render poses, virtual camera, matrices, rig correction
  projection/     - S² CameraRig, SphericalMap (Panini/Equirectangular/Cylinder), coverage controller, field ROI
  lens/           - KB4 fisheye model, single-camera lens preview
  stitch/         - Projection-agnostic CPU/GPU stitch executors + agreement tests
  calibration.rs  - Schema v3 Calibration (lenses, projection, framing, field ROI, archive schema)
  pose_control.rs - Interactive render-space pose control and intent dispatch
  source.rs       - FrameSource trait, FrameSet / NativeFrameSet, StreamLayout, CaptureTiming
  sink.rs         - OutputSink trait, OutputFrame, DeliveryFormat
  telemetry.rs    - Per-frame timing collection, bottleneck classification, sink health
```

## What it does NOT own

OS and GPU hardware FFI (`GpuContext` driver queries, CUDA, Vulkan, DMA-BUF, Metal, and D3D11 interop) lives in `reco-interop`. Source acquisition, codecs and network delivery live in `reco-io` or injected consumers. Concrete inference backends live in `reco-detect`. The core has no OS hardware-FFI, FFmpeg, GStreamer or ONNX/TensorRT dependency.

## Build

```bash
cargo build -p reco-core
cargo test -p reco-core --no-default-features  # CPU engine, session and rendering
cargo build -p reco-core --features profiling   # tracing spans; the application selects a subscriber
cargo doc --no-deps -p reco-core --open
```

Without the default `gpu` feature, construct `StitchSession::with_executor` with `Executor::Cpu`. Detection/tracking, coverage, immediate and lookahead scheduling, and NV12 sink delivery use the same session implementation. GPU constructors, imports and readback methods require `gpu`. The isolated `reco-core wgpu-free` step in `test-cpu-boundaries` ([`.github/workflows/rust-extended.yml`](../../.github/workflows/rust-extended.yml)) exercises this configuration and checks that its dependency graph excludes `wgpu`.
