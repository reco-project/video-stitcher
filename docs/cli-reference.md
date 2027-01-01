# CLI Reference

The `reco` command-line tool covers calibration, batch stitching, interactive preview, hardware inspection, and optional live camera capture.

## `reco stitch`

Batch-stitch camera recordings or RTSP streams into a panoramic or AI-tracked video, with optional simultaneous RTMP/RTMPS streaming.

```bash
# Basic stereo stitch
reco stitch left.mp4 right.mp4 -c match.json -o output.mp4

# Native full-panorama sizing (capped width)
reco stitch left.mp4 right.mp4 -c match.json --size native --max-width 5760 -o panorama.mp4

# Multi-segment recordings chained per camera (quote ';' in POSIX shells)
reco stitch "left_1.mp4;left_2.mp4" "right_1.mp4;right_2.mp4" -c match.json -o output.mp4

# Single frame-packed / replay recording (e.g. vertical stack from --replay; object detection is not supported on packed streams)
reco stitch replay.mkv --input-layout vstack -c match.json -o output.mp4

# AI tracking with lookahead buffering
reco stitch left.mp4 right.mp4 -c match.json -o tracked.mp4 \
  --model yolo26n.onnx --tracking field --lookahead 1.5 --panner-preset broadcast

# Explicit HEVC, 10-bit SDR, and HDR-to-SDR tone-mapping control
reco stitch left.mp4 right.mp4 -c match.json -o output.mp4 --codec hevc --bit-depth 10 --quality high
reco stitch hdr_l.mp4 hdr_r.mp4 -c match.json -o sdr.mp4 --codec h264 --tone-map bt2390
reco stitch left.mp4 right.mp4 -c match.json -o output.mp4 --encoder hevc_nvenc --quality-value 80

# Local crash-safe MKV recording + simultaneous RTMP stream
reco stitch left.mp4 right.mp4 -c match.json -o recording.mkv --container mkv \
  --stream-url "rtmp://a.rtmp.youtube.com/live2/<stream-key>"
```

> **Note:** Default ONNX Runtime builds handle zero-copy GPU-resident inputs automatically via `wgpu` compute preprocessing (or Metal on macOS). Pass `--no-zero-copy` when you need host-memory frames — for example with NCNN models, 90°/270° rotated cameras under `wgpu` detection, or to bypass GPU zero-copy decode while keeping hardware decode. Use `--container mkv` or `fmp4` for long recordings so partial files remain playable if interrupted.

<!-- generated:cli:stitch -->

## `reco calibrate`

Compute and verify camera alignment from overlapping footage, outputting a Schema v4 calibration JSON.

```bash
# Auto-sync via audio (with IMU fallback) and verify on held-out frames
reco calibrate left.mp4 right.mp4 -o match.json

# Explicit lens profiles, known temporal offset (ms), and trim windows
reco calibrate left.mp4 right.mp4 \
  --left-profile lens.json --right-profile lens.json \
  --sync-offset-ms 0 --skip-start 10 --skip-end 10 --frames 6 -o match.json

# Optional field-corner leveling (and blind touchline straightening) without IMU
reco calibrate left.mp4 right.mp4 \
  --field-corners "0:120,400;1:3700,410;1:3500,1900;0:250,1880" \
  --field-far-mid "1:1920,405" -o match.json

# Post-stitch refinement of an existing calibration with field corners (add --refine-optics to refine lenses)
reco calibrate left.mp4 right.mp4 \
  --refine match.json --field-corners corners.json --refine-optics -o match.json
```

<!-- generated:cli:calibrate -->

## `reco preview`

Open an interactive GPU preview window to inspect stitching, pan/zoom framing, and fine-tune calibration parameters live.

```bash
reco preview left.mp4 right.mp4 -c match.json
reco preview "left_1.mp4;left_2.mp4" "right_1.mp4;right_2.mp4" -c match.json \
  --width 1600 --height 900 --sync-offset-ms -66.7 --blend 0.05 --rig-tilt 1.5
```

<!-- generated:cli:preview -->

### Preview Controls

| Input | Action |
| --- | --- |
| `Space` | Play / pause |
| `N` / `P` | Step forward 1 frame / skip forward 30 frames |
| `[` / `]` | Seek backward / forward 5 seconds |
| `Home` | Seek to start |
| Left-drag or Arrow keys | Pan yaw and pitch |
| Scroll wheel or `+` / `-` | Zoom FOV in / out (`1°`–`150°`) |
| `C` | Toggle coverage boundary clamping |
| `R` | Start / stop preview MP4 recording (`reco_recording_<timestamp>.mp4`) |
| `1`–`0`, `B` | Live-tune calibration (yaw separation, framing yaw, right camera pitch, focal scale, `k1`, blend width) |
| `S` | Save adjusted calibration to `calibration_adjusted.json` |
| `Q` / `Esc` | Finalize active recording and quit |

## `reco info`

Inspect the active GPU adapter, zero-copy decode readiness, available hardware/software encoders across H.264/HEVC/AV1, container policies, compiled I/O backends, and AI detection providers. Pass `--json` for machine-readable output (logs are routed to `stderr` so `stdout` stays valid JSON).

```bash
reco info
reco info --json
```

<!-- generated:cli:info -->

## Optional Live Subcommands & Build Features

Default builds (`--features autocam,ort`) include `stitch`, `calibrate`, `preview`, and `info`. Additional subcommands and inference/capture backends are enabled at build time via Cargo features on `reco-cli`:

| Feature | Adds / Enables |
| --- | --- |
| `ort` *(default)* | CPU ONNX Runtime detection (`autocam`) |
| `cuda`, `tensorrt`, `tensorrt-native` | NVIDIA GPU / TensorRT detection |
| `coreml`, `directml`, `ncnn` | macOS CoreML, Windows DirectML, or lightweight NCNN CPU detection |
| `gstreamer` | `reco camera` subcommand for live stereo GStreamer capture (`--live-calibrate`) |
| `rpi` | Raspberry Pi FFmpeg SAND pixel-format extensions in `reco-io` |
| `profiling` | Chrome/Perfetto trace export via `tracing-chrome` |
