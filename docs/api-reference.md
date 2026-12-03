# API Reference

Reco is structured as modular Rust crates (`edition = "2024"`, MSRV **1.92**). Most integrations start with `reco-core` (engine, calibration, session traits) and optionally `reco-io` (FFmpeg files, encoders, `StitchJob`) and `reco-autocam` (AI tracking).

## Three API Layers

| Layer | Primary Entry Point | Crate | Best For |
| --- | --- | --- | --- |
| High-level batch job | `StitchJob` | `reco-io` | Unified `SourceSpec` (files, RTSP, GStreamer, libcamera) stitching with FFmpeg decode/encode, audio, RTMP, and lookahead budgets |
| Pull-based session | `StitchSession` / `StitchSessionBuilder` | `reco-core` | Custom `FrameSource` / `OutputSink` pipelines with threaded sinks, tracking, and telemetry |
| Push-based core | `StitchCore` | `reco-core` | Interactive preview windows, frame-by-frame rendering, live pose/calibration updates |

## Core Types (`reco-core`)

### Calibration & Geometry

- **`Calibration`** (`reco_core::calibration`) — Schema v2 document (`from_file`, `to_file`, `save_with_archive`, `validate`, `map_source_point`). Splits into `lenses: Vec<Lens>`, `projection: Projection` (`LShape`, `Cylinder`, `Panorama`), `framing: Framing` (`axis_offset`, `tilt`, `roll`), plus optional `sync_offset`, `field_roi`, `metadata`, and `archive` (up to 32 snapshots). Unknown fields are rejected.
- **`WorldPose` / `RenderPose`** (`reco_core::geometry`) — Camera orientation and field of view (`yaw`, `pitch`, `fov_degrees`). Output dimensions live separately in `ViewportSize { width, height }` (`reco_core::render::viewport`).

### GPU Context & Executors

- **`GpuContext`** (`reco_core::gpu`, requires `gpu` feature) — Initializes `wgpu` 28, selects the platform backend, queries optional NV12/P010/16-bit texture support, and reports adapter/driver metadata and `LookaheadMemoryBudget`.
- **`StitchExecutor` / `Executor`** (`reco_core::stitch`) — Unified execution enum (`Executor::Gpu(GpuExecutor)` or `Executor::Cpu(CpuExecutor)`). Building `reco-core` with `--no-default-features` omits `wgpu` entirely while keeping `CpuExecutor`, `StitchCore`, `StitchSession::with_executor`, geometry, calibration, and CPU NV12 delivery.

### Pluggable I/O Traits

```rust
use reco_core::sink::{OutputFrame, OutputSink, SinkError, SinkInput};
use reco_core::source::{FrameSet, FrameSource, SourceError, SourceInfo};
```

- **`FrameSource`** (`reco_core::source`) — Pulls synchronized `FrameSet` variants (`Yuv420p`, `Nv12`, `Rgba`, plus platform-gated zero-copy `GpuResident`, `MetalResident`, `D3d11Resident`, `NvmmResident`, `CudaRgba`) and exposes `input_format()`, `yuv_color()`, rotations, and `seek()`.
- **`OutputSink`** (`reco_core::sink`) — Consumes `OutputFrame<'_>` (`Nv12`, `P010`, or `Rgba8` as declared by `wants() -> SinkInput`) and implements `finish()`.

### `StitchSession` (Pull Pipeline)

```rust
use reco_core::calibration::Calibration;
use reco_core::gpu::GpuContext;
use reco_core::render::viewport::ViewportSize;
use reco_core::session::sinks::{SinkDelivery, SinkErrorPolicy, SinkOptions};
use reco_core::session::StitchSession;

let gpu = GpuContext::new().await?;
let calibration = Calibration::from_file("match.json")?;
let mut session = StitchSession::with_gpu(
    gpu,
    calibration,
    ViewportSize { width: 1920, height: 1080 },
    source,
)?;

session.add_sink(
    Box::new(encoder_sink),
    SinkOptions {
        delivery: SinkDelivery::Threaded { queue_depth: 2 },
        error_policy: SinkErrorPolicy::Abort,
    },
);

let result = session.run()?;
let telemetry = session.telemetry_snapshot();
```

- Use `StitchSession::with_executor` when running CPU-only or supplying a pre-configured `GpuExecutor`.
- Attach multiple sinks (for example, local file recording + RTMP stream with `SinkErrorPolicy::Detach` so network drops never abort recording).
- **Interactive preview & quick recording (GPU):** `prepare_preview_frame`, `present_preview_frame(&PreviewFrame, RenderPose, &TextureView, Option<i64>)`, `render_prepared_frame`, `resize_preview`, `update_calibration_preview`, `has_sinks`, and `finish_sinks`. When sinks are attached, `present_preview_frame` runs a single stitch render pass to feed both the display texture and GPU YUV conversion/readback while preserving explicit `pts_us` timestamps.
- Call `set_lookahead(frames, max_image_bytes)` to enable lookahead buffering with hard memory admission.

### `StitchCore` (Push & Low-Level Control)

`StitchCore` wraps an `Executor` for direct frame submission and interactive control:

- **Preview rendering (GPU):** `prepare_preview_frame` stages host or native zero-copy frames (CUDA, Metal, D3D11, DMA-BUF / NVMM) via `NativeImporter` into a 2-slot preview buffer; `render_to_view(&TextureView)` draws straight to a swapchain or UI texture.
- **Pose & live edits:** `advance_pose`, `constrain_render_pose`, `constrain_preview_pose`, `set_camera_rotations([i32; 2])`, `resize` / `resize_preview`, and `update_calibration` / `update_calibration_preview`.

### Detection & Tracking Traits

`reco-core::detect` defines domain-generic contracts (`Detector`, `DetectionFilter`, `Tracker`, `Panner`, `DetectionTarget`, `PipelineEventSink`). Concrete YOLO runtimes live in `reco-detect`, and sports framing presets (`AutocamConfig`, `TrackingMode`, `FieldPannerConfig`, `setup_autocam`) live in `reco-autocam`.

## Unified Sources & High-Level Job API (`reco-io`)

- **`SourceSpec` / `OpenedSource`** (`reco_io::source`, re-exported at `reco_io`) — Single declarative specification for every input backend: files (`SourceSpec::files`, `FileInput`, `SourceSpec::parse_inputs`), RTSP (`SourceSpec::rtsp`, `RtspInput`, `RtspConfig`), GStreamer live cameras (`SourceSpec::gstreamer`, `GstreamerConfig`, `GstreamerPixelFormat`, behind `gstreamer`), and Raspberry Pi CSI cameras (`SourceSpec::libcamera`, `LibcameraConfig`, behind `libcamera`).
- **`SourceSpec::open(SourceOpenOptions)`** — Opens any `SourceSpec` into an `OpenedSource` (which implements `FrameSource` and exposes `source_kind()`, `is_live()`, `total_frames()`, `into_source()`, and backend hooks), choosing interactive vs. batch mode (`SourceOpenOptions::interactive()` / `SourceOpenOptions::batch()`) with optional GPU zero-copy, cancellation token, and async decoder cleanup.
- **`StitchJob`** (`reco_io::StitchJob`) — For standard batch or live stitching without wiring `FrameSource` and encoders manually, call `reco_io::init()` and configure `StitchJob::new(source, calibration_path, output)` or `StitchJob::with_calibration(source, calibration, output)` with any `SourceSpec`, `ProcessingWindow`, encoder/container selection, audio passthrough, RTMP tee, and lookahead budgeting.

## Cargo Feature Flags

### `reco-core`

| Feature | Default | Description |
| --- | --- | --- |
| `gpu` | Yes | Enables `wgpu` 28 rendering, GPU YUV conversion, and platform zero-copy interop |
| `profiling` | No | Activates `profile_scope!` and `tracing` instrumentation spans (zero-cost when off) |

### `reco-io`

| Feature | Default | Description |
| --- | --- | --- |
| `ffmpeg` | Yes | FFmpeg file/RTSP decode, encoder catalog, muxers, audio passthrough, RTMP |
| `gpu` | Yes | Enables `reco-core/gpu` for zero-copy decode and GPU encoding paths |
| `gstreamer` | No | GStreamer live camera ingest (Linux / Jetson NVMM) |
| `libcamera` | No | Raspberry Pi CSI ingest via `rpicam-vid` |
| `v4l2` | No | Direct V4L2 camera capture |
| `rpi` | No | Raspberry Pi FFmpeg V4L2 M2M extensions |
| `profiling` | No | Enables `tracing` spans in I/O paths |
