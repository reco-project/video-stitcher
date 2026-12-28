# Desktop GUI

`reco-gui` is the Slint desktop application built directly on Reco's `wgpu` rendering and batch export engine. It covers loading clips or live RTSP feeds, calibrating a rig, drawing the field tracking region, previewing, and exporting or streaming without touching the terminal.

## Launching

Download a prebuilt release or build from source (`cargo build --release -p reco-gui`; see [Getting Started](./getting-started.md)). Preferences are saved under `<config>/reco/gui.json`.

## Loading Media

Open the right **Workspace** inspector (`Setup` tab) to load sources:

- **Video files** — Add one or more segments to **Left camera** and **Right camera** (or a single input clip for a mono panorama or single-stream rig calibration). Segments can be reordered or removed, and recent clips and calibrations are available from **Recent files…**.
- **Live RTSP** — Load a saved rig calibration first, then open **Connect live…**. Enter per-camera `rtsp://` URLs (masked and kept in memory only — never written to disk or logs), measured timestamp offsets in microseconds (`0` if cameras share a clock), and output FPS (e.g., `30` or `30000/1001`). Live mode disables timeline seeking, manual sync offset editing, field ROI editing, and quick recording.

## Calibration & Lens Profiles

- **Auto Calibrate** — In `Setup`, click **Auto Calibrate** (or **Re-calibrate**) on a stereo pair. Leave **Sync offset** blank for automatic audio/IMU sync, or enter an explicit offset in milliseconds. Expand **Calibration options** to keep supplied lenses fixed, choose frame count (`2`, `4`, `6`, or `8`), or skip trailing seconds. If verification returns `NeedsReview`, you can preview the candidate before saving.
- **Adjust tab** — Fine-tune **Seam blend**, **Seam position**, **Show seam line**, **Rig tilt** / **Rig roll**, **Sync offset** (file mode), and **Projection geometry** (**Yaw separation**, **Framing yaw**, **Right camera pitch**) live in the viewport.
- **Lens profiles** — Under **Lens**, open **Browse profiles...** to search 9,700+ embedded Gyroflow KB4 profiles (plus curated built-in Reco profiles, ranked by resolution and aspect ratio) and apply to Left, Right, or Both, or click **Load from file...** inside the picker for custom Reco/Gyroflow JSON files. Toggle **Lens preview (single camera)** to inspect each camera flat before stitching.
- **Saving** — Click **Save calibration** in the top bar whenever changes are pending. Calibrations are saved atomically with up to 32 archived snapshots inside the JSON file (`reco_io::calibration_archive::save_with_archive` in `crates/reco-io/src/calibration_archive.rs`).

## Field Tracking Region (ROI)

In `Setup` (file mode), click **Set four corners** under **Tracking region** to restrict AI detections to the pitch:

1. Playback pauses and the cursor switches to a crosshair.
2. Click four corners around the field in any order; Reco validates a convex quad in calibrated ray space (`crates/reco-core/src/projection/field.rs`, `crates/reco-gui/src/field_editor.rs`) and draws numbered handles (`1–4`).
3. Drag handles to refine (drag elsewhere to pan, scroll to zoom), then click **Apply corners** and save the calibration. Press `Esc` to cancel.

## Preview Controls & Shortcuts

The transport bar provides frame stepping (`|‹` / `›|`), play/pause, timeline scrubbing with the active export range highlighted, and viewport aspect ratio (`auto`, `16:9`, `4:3`, `21:9`). Toggle **Keep view inside coverage** in `Adjust → Camera` to prevent panning into black borders.

| Input | Action |
| --- | --- |
| `Space` | Play / pause |
| `Arrow keys` or mouse drag | Pan camera |
| `+` / `-` or scroll wheel | Zoom in / out (`1°`–`150°` FOV) |
| `[` / `]` | Seek backward / forward 5 seconds |
| `R` | Reset camera view |
| `F` / `F11` | Toggle fullscreen |
| `Esc` | Close dialog or cancel field corner editing |

**Quick recording** (`Adjust` tab, file mode) captures the live interactive viewport directly to disk in the same stitch render pass with monotonic wall-clock presentation timestamps; use full **Export…** for frame-exact source-timeline batch encoding and AI tracking.

## Export & Live RTMP Streaming

Click **Export…** (or **Record / publish…** in live mode). Preview pauses during export to free GPU memory.

- **Output** — Pick destination file, source audio track (or none), resolution (`720p`, `1080p`, `2K`, `4K`, or `Native panorama`), codec (`h264`, `hevc`, `av1`; HDR inputs automatically select 10-bit HEVC when supported), quality (`fast`, `balanced`, `high`), optional start/end trim range, replay recording, and `.jsonl` AI debug events.
- **Simultaneous RTMP / RTMPS** — Enable **Also stream to RTMP / RTMPS** to push H.264 + AAC/MP3 alongside the local recording (credentials stay masked in memory only). Network drops never interrupt the local file.
- **AI Tracking** — Pick a YOLO `.onnx` model, choose `field`, `ball`, or `sweep` mode, set detection interval, style preset (`broadcast`, `action`, `frame_all`), pitch lock, lookahead (`0.0`–`10.0s`, default `1.5s`; automatically falls back to compressed packet-ring or two-pass execution on offline files when memory is constrained), and optional advanced panner parameters.
- **Export diagnostics** — Expand **Export diagnostics** (or **Last export**) in the `Adjust` tab to inspect live FPS, average/p99 host frame time, per-stage timing (`source wait`, `upload`, `stitch`, `readback`, `submit`, `sink wait`), bottleneck classification, pipeline delay, sink health, active GPU, tracking stats, and overlapped output worker / backpressure.
