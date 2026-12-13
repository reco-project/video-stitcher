# Reco Video Stitcher

**Open-source GPU-accelerated panoramic sports camera software. Desktop app with AI tracking and a CLI.**

[![CI](https://github.com/reco-project/video-stitcher/actions/workflows/rust.yml/badge.svg)](https://github.com/reco-project/video-stitcher/actions)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

Stitch two camera feeds into a seamless panoramic sports view with AI-powered automatic camera control. No subscriptions, no vendor lock-in. The CLI and Slint-based desktop app share the same Rust engine.

## Features

- **GPU-first pipeline** - Real-time stitching via wgpu 28 (Vulkan / Metal / DX12)
- **Zero-copy decode** - Supported batch and interactive file preview paths share native decode surfaces with the GPU.
- **AI ball + player tracking** - YOLO detection via ONNX Runtime (CPU / CUDA / TensorRT / CoreML / DirectML), native TensorRT `.engine`, native CoreML `.mlmodelc`, or NCNN, with lookahead and density-peak player clustering
- **Automatic calibration** - Direct image alignment with optional lens profiles, estimated optics, independent overlap checks and audio / IMU temporal sync
- **Live production** - GStreamer camera ingest (Linux / Jetson CSI), push-based `Session::submit_frame` for live streams, stacked-video pack/unpack
- **Cross-platform** - Linux / macOS / Windows desktop, NVIDIA Jetson Orin, cloud workers

## Quick start

```bash
# Build the CLI
cargo build --release -p reco-cli

# Calibrate two cameras (pixel overlap and audio/IMU sync)
./target/release/reco calibrate left.mp4 right.mp4 -o match.json

# Stitch a panoramic video
./target/release/reco stitch left.mp4 right.mp4 -c match.json -o panorama.mp4

# Stitch with AI tracking (field mode: ball + players)
./target/release/reco stitch left.mp4 right.mp4 -c match.json -o tracked.mp4 \
    --model yolo.onnx --tracking field

# Pick a framing preset (broadcast | action | frame_all); --panner-config
# JSON overlays individual knobs on top
./target/release/reco stitch left.mp4 right.mp4 -c match.json -o tracked.mp4 \
    --model yolo.onnx --tracking field --panner-preset action

# Interactive preview with pan/zoom
./target/release/reco preview left.mp4 right.mp4 -c match.json

# Preview a pre-stitched panorama using a cylinder calibration
./target/release/reco preview panorama.mp4 -c cylinder.json

# Live camera stitching (build reco-cli with --features gstreamer, plus --features tensorrt-native for .engine models)
./target/release/reco camera --left-device 0 --right-device 1 \
    -c match.json -o live.mkv --container mkv \
    --model yolo.engine --tracking field

# RTSP video inputs whose decoded media timestamps already share an origin
./target/release/reco stitch rtsp://camera-a/live rtsp://camera-b/live \
    -c match.json -o live.mkv --rtsp-fps 30 --rtsp-offsets-us=0,0

# Keep a recording while publishing the same encoded feed at media speed
./target/release/reco stitch left.mp4 right.mp4 -c match.json -o match.mp4 \
    --codec h264 --stream-url rtmp://127.0.0.1/live/example
```

Stitched exports default to 8-bit H.264 for SDR and select 10-bit HEVC Main 10 for sources tagged HLG, PQ or BT.2020. HDR export preserves the source primaries, transfer and matrix tags and requires GPU rendering. Native P010 decoding retains the source's 10-bit precision. Host-backed file decoding supplies 8-bit input to the renderer. Use MP4, MOV or Matroska for HDR export. FLV and RTMP publishing are incompatible with 10-bit export.

RTSP input uses TCP. Compatible Linux CUDA/Vulkan jobs retain GPU images through synchronization and lookahead; other configurations and interactive GUI preview use host-backed images. `--no-zero-copy` requests host delivery without disabling hardware decoding. Supply one measured media timestamp offset per input; `0,0` is only correct for an already shared timeline, not independently started cameras. `stitch --help` exposes bounded wait, skew, reuse age and timeout controls. Unexpected disconnects, clock resets and expired images fail visibly instead of reconnecting or reporting success. `--audio-source 0` (the default) copies available audio from the first input; select another zero-based input index or `none`. Live audio uses that camera's existing connection and the selected video timeline, with bounded buffering and no mixing or transcoding. The output container must support the source audio codec; RTMP copy requires AAC or MP3. The loopback tests in `crates/reco-io/src/rtsp/tests.rs` cover source boundaries and A/V phase through startup and lookahead; its CLI integration test uses `RECO_TEST_CLI` to select the binary.

Optional RTMP/RTMPS publishing runs on an isolated `egress::PacketTee` worker with bounded keyframe-aligned queue recovery. Recording continues unaffected if optional publishing stalls, drops packets, or fails, and the CLI/GUI report stream state separately. H.264 video and selected AAC/MP3 source audio share compressed packets; without source audio the stream gets silent AAC, not microphone capture. Active network output is paced at media speed (stopping pacing immediately if optional publishing terminates); ordinary file exports remain unrestricted. Deterministic tests in `crates/reco-io/src/egress/tests.rs` cover local-recording isolation, keyframe overflow recovery, shared audio packets, pacing, and `rtmps://` TLS certificate verification. External-service authentication and playback are separate acceptance checks.

In the GUI, load the rig calibration, then choose **Setup → Connect live…** and enter each camera's URL, timestamp offset and output frame rate. **Record / publish** uses the same processed-output job with optional source audio and RTMP/RTMPS publishing; file export also offers publishing. Preview pauses during output. **Stop and save** finalizes the live recording; reconnect explicitly to resume preview. Live input does not support seeking, file-frame sync offsets or quick recording. The GUI lifecycle tests in `crates/reco-gui/src/network/tests.rs` cover opening cancellation, stale results, polling and recorded audio; `crates/reco-gui/src/ui_tests.rs` covers form editing and publishing controls.

## Logging

Reco uses `RUST_LOG` for its own CLI/library logs. If `RUST_LOG` is unset,
the CLI defaults to `info`; set it explicitly when you want more or less
output.

```bash
# Show debug messages from Reco and dependencies
RUST_LOG=debug ./target/release/reco stitch left.mp4 right.mp4 -c match.json -o out.mp4

# Set 'info' level debug for default, 'debug' only for certain crates
RUST_LOG='info,reco_io=debug,reco_autocam=debug' \
    ./target/release/reco stitch ...

# Quieter normal run
RUST_LOG=warn ./target/release/reco stitch left.mp4 right.mp4 -c match.json -o out.mp4
```

Raw FFmpeg and libva messages are controlled separately because they write
outside Rust's logger. Reco keeps them quiet by default; opt in when debugging
codec, hardware decode, or driver setup issues:

```bash
# Show FFmpeg's own diagnostics
RECO_FFMPEG_LOG=debug ./target/release/reco stitch left.mp4 right.mp4 -c match.json -o out.mp4

# Linux: show libva driver messages again
LIBVA_MESSAGING_LEVEL=2 ./target/release/reco stitch left.mp4 right.mp4 -c match.json -o out.mp4
```

## Architecture

Eight Rust crates. Strict dependency direction keeps the engine reusable as a library.

```
reco-interop     OS/GPU hardware FFI (GpuContext, CUDA, Vulkan, DMA-BUF, Metal, D3D11).
reco-core        GPU stitching engine (wgpu), shared pose control. No I/O, no domain logic.
reco-io          FFmpeg decode/encode, RTSP/RTMP egress, GStreamer, SourceSpec & StitchConfig/run_stitch_job API, stacked-video pack/unpack.
reco-detect      Inference backends: ORT (CPU/CUDA/TensorRT/CoreML/DirectML), native CoreML, NCNN, native TensorRT.
reco-autocam     Panners (field, ball, sweep), ROI filters.
reco-calibrate   Direct pixel alignment, stereo optimization, lens database, luma-only calibration API.
reco-cli         Terminal consumer: stitch / calibrate / preview / info (+ feature-gated camera).
reco-gui         Slint desktop consumer with wgpu preview + export UI.
```

**Dependency direction:** `reco-cli` and `reco-gui` sit at the top (`reco-cli` accesses `reco-detect` through `reco-autocam`), `reco-autocam` optionally uses `reco-detect`, `reco-calibrate` optionally uses `reco-io` (`io` feature), every engine/consumer crate builds on `reco-core`, and `reco-core` / `reco-io` / `reco-detect` build on `reco-interop` for GPU/OS hardware FFI.

`Session` unifies push, interactive preview, and batch ingestion: consumers can push frames via `Session::submit_frame`, drive interactive preview/quick recording via `prepare_preview_frame` / `present_preview_frame` / `render_to_view`, or run pull-based batch pipelines via `Session::run`.

## Building

Linux x86-64 desktop archives produced by the [release workflow](.github/workflows/release.yml) bundle FFmpeg and CPU ONNX Runtime. They target Ubuntu 24.04 or compatible systems with glibc 2.39; graphics drivers remain system dependencies. Keep the extracted directory together. Matching source archives include Reco, vendored Rust dependencies and native dependency sources. See the [SDK and packaging checks](scripts/SDK.md) for validation and platform boundaries. Source builds can use their own native FFmpeg installation; this desktop baseline does not apply to ARM/Jetson builds.

Prerequisites: Rust **1.92+** (workspace MSRV), FFmpeg development libraries, pkg-config, clang.

```bash
# Ubuntu / Debian (apt)
sudo apt install libavcodec-dev libavformat-dev libavutil-dev \
    libswscale-dev libavdevice-dev libavfilter-dev libswresample-dev \
    libfontconfig1-dev pkg-config clang libclang-dev

# macOS (Homebrew)
brew install ffmpeg pkg-config

# Windows: FFmpeg 7+ development binaries + LLVM/Clang, set FFMPEG_DIR env var

# Build everything
cargo build --release
```

### Feature flags

Workspace feature flags exist only at real external, platform, or packaging dependency boundaries.

| Feature | Crates | Purpose |
|---|---|---|
| `gpu` (default) | `reco-interop`, `reco-core`, `reco-io` | `wgpu` GPU stitching, native texture interop, GPU atlas replay; disable for wgpu-free / Android CPU builds |
| `ffmpeg` (default) | `reco-io` | FFmpeg decode/encode, RTSP/RTMP egress, `StitchConfig` / `run_stitch_job`, and stacked-video replay wrappers |
| `gstreamer` | `reco-io`, `reco-cli` | GStreamer live camera ingest (Linux / Jetson CSI) and live JPEG snapshots |
| `rpi` | `reco-io`, `reco-cli` | Raspberry Pi FFmpeg hardware codec hooks |
| `autocam` (default) / `detectors` | `reco-cli`, `reco-gui` / `reco-autocam`, `reco-cli` | Opt-out boundary separating pure CPU panning/tracking from `reco-detect` + `wgpu` |
| `ort` (default) | `reco-detect`, `reco-autocam`, `reco-cli`, `reco-gui` | ONNX Runtime inference (CPU default) |
| `cuda`, `tensorrt`, `coreml`, `directml` | `reco-detect`, `reco-autocam`, `reco-cli`, `reco-gui` | Hardware execution providers on top of `ort` |
| `load-dynamic` | `reco-detect`, `reco-autocam`, `reco-cli`, `reco-gui` | Dynamically load `libonnxruntime` at runtime (desktop bundles) |
| `tensorrt-native` | `reco-detect`, `reco-autocam`, `reco-cli`, `reco-gui` | Native TensorRT for `.engine` files (Jetson, no ORT glibc dep) |
| `ncnn` | `reco-detect`, `reco-autocam`, `reco-cli`, `reco-gui` | NCNN inference backend for mobile / embedded |
| `io` | `reco-calibrate` | File-based calibration via `reco-io` |
| `automation` | `reco-gui` | Dev/CI headless preload and auto-export hook (`RECO_AUTOLOAD` / `RECO_AUTOEXPORT`) |
| `profiling` | workspace | `tracing` (+ `tracing-chrome` in `reco-cli`) instrumentation, zero-cost when off |

Example combined build:

```bash
cargo build --release -p reco-cli --no-default-features --features autocam,tensorrt-native,gstreamer,profiling
```

## Development

```bash
cargo test --all              # Run all tests
cargo clippy --all-targets -- -D warnings   # Lint (zero warnings policy)
cargo fmt --all -- --check    # Format check
cargo doc --no-deps --open    # Generate docs
cargo deny check              # Supply-chain gates (advisories / licenses / bans / sources)
```

Profiling a 300-frame stitch:

```bash
cargo run --release -p reco-cli --features profiling -- \
    stitch left.mp4 right.mp4 -c match.json -o out.mp4 --max-frames 300
# Produces reco-trace.json — open in https://ui.perfetto.dev
```

## Privacy

The desktop app checks GitHub for updates. Usage reporting is optional and disabled by default. Submitting a bug report sends that report. Camera connections and publishing use the destinations you configure.

## License

**AGPL-3.0-only.** See [LICENSE](LICENSE). Contributor terms are in [CONTRIBUTING.md](CONTRIBUTING.md#contributor-license-agreement): by submitting a PR you grant the maintainer the right to relicense contributions, which keeps dual-licensing on the table for future commercial distribution.

Questions about commercial licensing can be directed to the project maintainer; there is no public paid tier today.

## Community

- [Website](https://reco.cam) - Landing page
- [Forum](https://forum.reco-project.org) - Questions, showcase, feature requests
- [Issues](https://github.com/reco-project/video-stitcher/issues) - Bug reports + feature tracking
- [v1 archive](https://github.com/reco-project/video-stitcher-v1) - Legacy Electron / Python version (predecessor to this Rust rewrite)
