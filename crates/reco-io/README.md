# reco-io

Pluggable frame I/O backends + end-to-end orchestration for `reco-core`.

## What it owns

- **Unified source specification** (`SourceSpec` / `OpenedSource`, unconditional data model) — single declarative API for local files, stacked files (`StackedFile`), RTSP streams, and GStreamer cameras.
- **FFmpeg decode / encode** (`ffmpeg`, default). Hardware codecs remain available without wgpu; FFmpeg chooses and opens its own devices.
- **Native textures and GPU stitching** (`gpu`, default). CUDA/Vulkan and VA-API DMA-BUF/Vulkan imports on Linux, D3D11VA/DX12 on Windows, and VideoToolbox/Metal on macOS. Disabling this feature retains host frame I/O and CPU stitching, not native texture delivery.
- **GStreamer camera ingest** (`gstreamer` feature) — `nvarguscamerasrc` CSI pipelines for Jetson (including NVMM DMA-BUF), V4L2 for desktop cameras, dual-source NV12/I420 appsink.
- **Raspberry Pi codecs** (`rpi` feature) — Raspberry Pi FFmpeg SAND pixel-format extensions.
- **`StitchConfig` / `run_stitch_job`** — declarative batch/live orchestrator on top of `reco_core::Session`: source, encoder, audio passthrough, panner, replay, and live egress. Consumed by reco-cli and reco-gui.
- **`egress`** (transport-agnostic engine unconditional; FFmpeg adapters under `ffmpeg`) — generic asynchronous live egress engine (`LiveEgress`, `EgressSender`, `PacketSink`, `EgressControl`, `StreamMonitor`) with freshness-aware bounded GOP queuing, cooperative deadlines/cancellation, idle transport polling, backoff/retry classification, and bounded shutdown; crate-internal FFmpeg adapters isolate local master recording from live RTMP/RTMPS network stalls or drops.
- **Stacked-video** (CPU pack/unpack primitives unconditional; FFmpeg wrappers under `ffmpeg`, GPU atlas recorder under `ffmpeg` + `gpu`) - `GridLayout` + `pack_yuv420p` / `unpack_yuv420p`, `StackedEncoder`, `FileSource::with_stacked_grid` / `SourceSpec::StackedFile`, `ReplayRecordingSource` decorator, `GpuAtlasRecorder` sink for GPU-resident replay.
- **Calibration archive persistence** (unconditional) — atomic calibration saving with flat archive history and UTC timestamps (`calibration_archive` module).
- **Capture selection**: `frame_sync::Selector` pairs timestamped image handles with explicit wait, skew and reuse limits. A caller can report a missing output slot and call `skip_pending` after its deadline without flushing future captures. Ordering, owner release and recovery are exercised in `src/live_sync.rs`; this does not change a source adapter's error policy.

## Dependencies

Depends on `reco-core` and `reco-interop`. No other workspace crates. Disable default features to omit wgpu; enable only the required I/O backends. The isolated `reco-io wgpu-free` lanes in `.github/workflows/rust-extended.yml` check this dependency boundary and run host behavior tests.

## Build

```bash
cargo build -p reco-io
cargo build -p reco-io --features gstreamer,profiling
cargo build -p reco-io --no-default-features --features ffmpeg
```
