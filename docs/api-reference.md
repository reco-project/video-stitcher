# API Reference

Reco is structured as modular Rust crates (`edition = "2024"`, MSRV **1.92**). Most integrations start with `reco-core` (engine, calibration, session traits) and optionally `reco-io` (FFmpeg files, encoders, `egress`, `run_stitch_job`) and `reco-autocam` (AI tracking).

## Two API Layers

| Layer | Primary Entry Point | Crate | Best For |
| --- | --- | --- | --- |
| High-level batch job | `StitchConfig` / `run_stitch_job` | `reco-io` | Unified `SourceSpec` (files, RTSP, GStreamer) stitching with FFmpeg decode/encode, audio, `egress::PacketTee` RTMP, and lookahead budgets |
| Unified core session | `Session` | `reco-core` | Both pull (`FrameSource` / `OutputSink`, threaded sinks, lookahead, telemetry) and push/interactive preview (`submit_frame`, `prepare_preview_frame`, `present_preview_frame`, `render_to_view`, live pose/calibration updates) |

## Core Types (`reco-core`)

### Calibration & Geometry

- **`Calibration`** (`reco_core::calibration`) — Schema v4 document (`from_file`, `to_file`, `validate`, `map_source_point`). Splits into `lenses: Vec<Lens>`, `projection: Projection` (`CameraRig`, `Panini`, `Equirectangular`, `Cylinder`), `framing: Framing` (`yaw`, `tilt`, `roll`), plus optional `sync_offset_us`, `sync_drift_ppm`, `field_corners`, `metadata`, and `archive` (up to 32 snapshots; atomic archive saving lives in `reco_io::calibration_archive::save_with_archive`). Unknown fields are rejected.
- **`WorldPose` / `RenderPose`** (`reco_core::geometry`) — Camera orientation and field of view (`yaw`, `pitch`, `fov_degrees`). Output dimensions live separately in `ViewportSize { width, height }` (`reco_core::render::viewport`).

### GPU Context & Executors

- **`GpuContext`** (`reco_interop::gpu`, re-exported at `reco_core::gpu`, requires `gpu` feature) — Initializes `wgpu` 28, selects the platform backend, queries optional NV12/P010/16-bit texture support, and reports adapter/driver metadata and raw `DeviceMemoryInfo` (consumed by `reco_core::gpu::lookahead_memory_budget` to compute `LookaheadMemoryBudget`).
- **`Executor`** (`reco_core::stitch`) — Unified execution enum (`Executor::Gpu(Box<GpuExecutor>)` or `Executor::Cpu(Box<CpuExecutor>)`). Building `reco-core` with `--no-default-features` omits `wgpu` entirely while keeping `CpuExecutor`, `Session::with_executor`, geometry, calibration, and CPU NV12 delivery.

### Pluggable I/O Traits

```rust
use reco_core::sink::{OutputFrame, OutputSink, SinkError, SinkInput};
use reco_core::source::{FrameSet, FrameSource, SourceError, SourceInfo};
```

- **`FrameSource`** (`reco_core::source`) — Pulls synchronized `FrameSet` variants (`Yuv420p`, `Nv12`, `P010`, plus platform-gated `Native(NativeFrameSet)` carrying `Cuda`, `DmaBuf`, `Metal`, or `D3d11`) and exposes `input_format()`, `sample_format()`, `yuv_color()`, `camera_rotations()`, and `seek()`.
- **`OutputSink`** (`reco_core::sink`) — Consumes `OutputFrame<'_>` carrying `PixelFormat` (`Nv12`, `Yuv420p`, `P010`, or `Rgba8`, declared via `wants() -> SinkInput::CpuBytes(...)`) and implements `finish()`. `Session::add_sink` delivers packed `Nv12` (8-bit) or `P010` (10-bit) frames and rejects `Rgba8` sinks at attach time (`validate_sink` in `crates/reco-core/src/session/sinks.rs`); on CPU sessions, sinks may opt into planar `Yuv420p` delivery via `prefers_yuv420p()` (negotiated automatically when every attached sink opts in).

### `Session` (Unified Pull, Push, and Preview Pipeline)

```rust
use std::path::Path;
use std::sync::atomic::AtomicBool;
use reco_core::calibration::Calibration;
use reco_core::gpu::{GpuContext, OutputFormat};
use reco_core::render::viewport::ViewportSize;
use reco_core::session::{Session, SessionConfig, SinkDelivery, SinkErrorPolicy, SinkOptions};
use reco_core::source::FrameSource;

let gpu = GpuContext::new().await?;
let calibration = Calibration::from_file(Path::new("match.json"))?;
let mut session = Session::with_gpu(
    gpu,
    SessionConfig {
        calibration,
        viewport_size: ViewportSize { width: 1920, height: 1080 },
        stream_layout: source.info().layout,
        // `Rgba8Unorm` selects 8-bit NV12 delivery; use `Rgb10a2Unorm` for 10-bit P010.
        output_format: OutputFormat::Rgba8Unorm,
        input_format: source.input_format(),
    },
)?;

session.add_sink(
    Box::new(encoder_sink),
    SinkOptions {
        delivery: SinkDelivery::Threaded { queue_depth: 2 },
        on_error: SinkErrorPolicy::Abort,
    },
)?;

let interrupted = AtomicBool::new(false);
let result = session.run(&mut source, u64::MAX, &interrupted, None)?;
session.finish()?;
let telemetry = session.telemetry_snapshot();
```

- Use `Session::with_executor` when running CPU-only or supplying a pre-configured `GpuExecutor`.
- Attach multiple sinks (for example, local file recording + RTMP stream with `SinkErrorPolicy::Detach` so network drops never abort recording).
- **Direct push & interactive preview (GPU/CPU):** `submit_frame`, `render_frame`, `prepare_preview_frame` (stages host or native CUDA/Metal/D3D11/DMA-BUF frames into a 2-slot preview buffer), `render_to_view(&PreviewFrame, RenderPose, &TextureView)`, `present_preview_frame(&PreviewFrame, RenderPose, &TextureView, Option<i64>)`, `render_prepared_frame`, `render_lens_preview`, `set_output_color_mode(OutputColorMode)` (passthrough or single-pass BT.2390 / Reinhard HDR-to-SDR tone-mapping), `advance_pose`, `constrain_render_pose`, `resize` / `resize_preview`, `update_calibration` / `update_calibration_preview`, `has_sinks`, and `finish_sinks`. When sinks are attached, `present_preview_frame` runs a single stitch render pass to feed both the display texture and GPU YUV conversion/readback while preserving explicit `pts_us` timestamps.
- Call `set_lookahead(frames, max_image_bytes)` to enable lookahead buffering with hard memory admission.

### Detection & Tracking Traits

`reco-core::detect` defines domain-generic contracts (`Detector`, `DetectionFilter`, `Tracker`, `Panner`, `PipelineEventSink`). Concrete YOLO runtimes live in `reco-detect`, and sports framing presets (`AutocamConfig`, `TrackingMode`, `FieldPannerConfig`, `setup_autocam`) live in `reco-autocam`.

## Unified Sources & High-Level Job API (`reco-io`)

- **`SourceSpec` / `OpenedSource`** (`reco_io::source`, re-exported at `reco_io`) — Single declarative specification for `FrameSource`-backed inputs: files (`SourceSpec::files`, `FileInput`, `SourceSpec::parse_inputs`), frame-packed stacked files (`SourceSpec::stacked_file` / `SourceSpec::StackedFile`), RTSP (`SourceSpec::rtsp`, `RtspInput`, `RtspConfig`), and GStreamer live cameras (`SourceSpec::gstreamer`, `GstreamerConfig`, `GstreamerPixelFormat`). The `SourceSpec` types and constructors compile unconditionally; opening a backend whose Cargo feature (`ffmpeg` or `gstreamer`) is disabled returns `SourceError::Init`.
- **`SourceSpec::open(SourceOpenOptions)`** — Opens any `SourceSpec` into an `OpenedSource` (which implements `FrameSource` and exposes `kind()`, `is_live()`, `is_seekable()`, `decode_mode()`, `defer_cleanup()`, `stop()`, and `into_frame_source()`), choosing interactive vs. batch mode (`SourceOpenOptions::interactive()` / `SourceOpenOptions::batch()`) with optional GPU zero-copy, cancellation token, and async decoder cleanup.
- **`StitchConfig` / `run_stitch_job`** (`reco_io::stitch_job`, re-exported at `reco_io`) — For standard batch or live stitching without wiring `FrameSource` and encoders manually, call `reco_io::init()`, populate a declarative `StitchConfig` with `StitchInput`, `CalibrationInput`, `OutputGeometry`, encoder/container selection, audio passthrough, RTMP tee (`egress::PacketTee`), and lookahead budgeting, and pass it to `run_stitch_job(input, calibration, output, config, hooks, interrupted)`.

## Cargo Feature Flags

### `reco-interop`

| Feature | Default | Description |
| --- | --- | --- |
| `gpu` | Yes | Enables `wgpu` 28 `GpuContext` and platform zero-copy FFI (CUDA, Vulkan, DMA-BUF, Metal, D3D11) |
| `profiling` | No | Enables `tracing` instrumentation spans (zero-cost when off) |

### `reco-core`

| Feature | Default | Description |
| --- | --- | --- |
| `gpu` | Yes | Enables `wgpu` 28 rendering, GPU YUV conversion, and `reco-interop/gpu` native frame import |
| `profiling` | No | Activates `profile_scope!` and `tracing` instrumentation spans (zero-cost when off) |

### `reco-io`

| Feature | Default | Description |
| --- | --- | --- |
| `ffmpeg` | Yes | FFmpeg file/RTSP decode, encoder catalog, muxers, audio passthrough, RTMP |
| `gpu` | Yes | Enables `reco-core/gpu` and `reco-interop/gpu` for zero-copy decode and GPU encoding paths |
| `gstreamer` | No | GStreamer live camera ingest (Linux / Jetson NVMM) |
| `rpi` | No | Raspberry Pi FFmpeg SAND pixel-format extensions |
| `profiling` | No | Enables `tracing` spans in I/O paths |
