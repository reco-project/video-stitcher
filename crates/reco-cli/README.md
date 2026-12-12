# reco-cli

Command-line tools for calibration, stitching and preview.

## Commands

| Command | Purpose |
|---|---|
| `reco stitch` | Batch: stitch camera files, stacked recordings (`--input-layout`, without AI object detection), or RTSP feeds into a panoramic output, optionally with AI tracking (separate streams), RTMP streaming, and replay |
| `reco calibrate` | Compute S² `CameraRig` alignment from two overlapping videos, write `match.json` |
| `reco preview` | Interactive GPU preview (winit window) with keyboard pan/zoom |
| `reco camera` | Live stitching from two GStreamer sources (Jetson CSI, V4L2; requires `--features gstreamer`) |
| `reco libcamera` | Live stitching from Raspberry Pi CSI cameras via `rpicam-vid` (requires `--features libcamera`) |
| `reco info` | Report GPU backend + capabilities, decode paths, encoders, and AI detectors (`--json`) |

## Build

```bash
cargo build --release -p reco-cli                                  # default (ort-backed detection)
cargo build --release -p reco-cli --features tensorrt-native       # Jetson
cargo build --release -p reco-cli --features gstreamer,profiling   # live + tracing
```

## Output containers

`--container mp4` (default), `fmp4` (alias `mp4-fragmented`), `mkv`, `mov`, `flv` (SDR H.264/RTMP). MKV or `fmp4` is recommended for live or long recordings: partial files survive unclean shutdowns.

## Reference

See [../../README.md](../../README.md) for the workspace-level architecture + install path. Per-command help: `reco <command> --help`.
