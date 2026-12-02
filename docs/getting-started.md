# Getting Started

Reco turns two overlapping camera feeds (or a pre-stitched panorama) into a single auto-tracked sports video or live stream. You can use the desktop app with no terminal, or build the CLI and Rust library from source.

## Desktop App (Fastest)

Prebuilt releases for Linux, macOS, and Windows bundle the desktop GUI (`reco-gui`), CLI (`reco`), FFmpeg **9.0.2**, and CPU ONNX Runtime **1.24.4** (Linux bundles target Ubuntu 24.04 / glibc ≤ 2.39; GPU drivers stay external).

Download the latest release from [GitHub Releases](https://github.com/reco-project/video-stitcher/releases) and see the [Desktop GUI](./gui-guide.md) guide.

## Prerequisites (Building from Source)

- **Rust 1.92+** (Rust 2024 edition)
- **GPU with Vulkan, Metal, or DirectX 12** — optional for CLI batch stitching (`--cpu` runs headless CPU fallback), required for preview and the desktop GUI. Override backend selection with `WGPU_BACKEND=vulkan|dx12|metal|gl`.
- **FFmpeg development libraries & Clang**:
  - **Ubuntu / Debian:**
    ```bash
    sudo apt install libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
      libavdevice-dev libavfilter-dev libswresample-dev pkg-config clang
    ```
  - **macOS:**
    ```bash
    brew install ffmpeg pkg-config
    ```
  - **Windows:** Install FFmpeg 7+ development binaries and LLVM/Clang, and set `FFMPEG_DIR`.

> **Note:** Dual-output RTMP/RTMPS streaming requires **FFmpeg 8+**. Default source builds download CPU ONNX Runtime automatically; pass `--features cuda`, `tensorrt`, `coreml`, `directml`, `tensorrt-native`, or `ncnn` to enable hardware or embedded inference backends.

## Build

```bash
git clone https://github.com/reco-project/video-stitcher.git
cd video-stitcher

# Build both CLI (`reco`) and desktop app (`reco-gui`)
cargo build --release

# Or build just one binary
cargo build --release -p reco-cli
cargo build --release -p reco-gui
```

Verify your GPU adapter and available hardware encoders:

```bash
./target/release/reco info
```

## First Stitch (CLI)

### 1. Calibrate the camera rig

Pass two overlapping videos from your fixed stereo rig. Reco automatically synchronizes them via native gyroscope (IMU) or audio correlation, aligns the lenses, and verifies the fit on held-out frames:

```bash
./target/release/reco calibrate left.mp4 right.mp4 -o match.json
```

If automatic sync cannot determine the timing offset, pass `--sync-offset <frames>` (`0` if already synced). You can reuse `match.json` for every future match recorded on the same rig.

### 2. Preview interactively

Check seam alignment, pan/zoom framing, and tweak parameters live:

```bash
./target/release/reco preview left.mp4 right.mp4 -c match.json
```

Use `Space` to play/pause, drag or arrow keys to pan, scroll or `+`/`-` to zoom, and `S` to save adjustments. See [CLI Reference](./cli-reference.md#preview-controls) for all controls.

### 3. Stitch and export

```bash
# Standard 1080p export
./target/release/reco stitch left.mp4 right.mp4 -c match.json -o panorama.mp4

# With AI tracking (add --no-zero-copy on default CPU ONNX Runtime builds)
./target/release/reco stitch left.mp4 right.mp4 -c match.json -o tracked.mp4 \
  --model yolov8n.onnx --tracking field --no-zero-copy

# Multi-segment recordings chained per camera
./target/release/reco stitch "left_1.mp4;left_2.mp4" "right_1.mp4;right_2.mp4" \
  -c match.json -o match.mp4
```

## Next Steps

- [Desktop GUI](./gui-guide.md) — interactive calibration, field ROI editor, export, and RTMP streaming
- [CLI Reference](./cli-reference.md) — every `reco` subcommand and flag
- [Supported Cameras](./supported-cameras.md) — rig requirements, KB4 lens profiles, and sync behavior
- [Architecture](./architecture.md) — pipeline overview, crates, and system boundaries
