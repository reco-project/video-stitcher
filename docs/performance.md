# Performance

Reco's GPU pipeline runs stitching, color conversion, and downsampling on `wgpu` while decoupling disk/network encoding onto dedicated worker threads.

## GPU Backend Selection

`reco-core` uses `wgpu` 28 with `HighPerformance` adapter selection and picks the safest native backend per platform:

| Platform | Default Backend | Notes |
| --- | --- | --- |
| Linux | Vulkan | Raspberry Pi 5 (`v3d`) auto-selects OpenGL (`gl`) to avoid V3DV black frames |
| Windows | DirectX 12 | Vulkan is excluded by default due to AMD driver heap-corruption bugs |
| macOS / iOS | Metal | Native unified-memory path |

Override automatic selection with `WGPU_BACKEND`:

```bash
WGPU_BACKEND=vulkan reco stitch left.mp4 right.mp4 -c match.json -o out.mp4
WGPU_BACKEND=gl reco info
```

## NV12 / P010 Conversion & Triple Buffering

Instead of reading back full 32-bit RGBA frames over PCIe, `YuvConverter` runs a GPU compute shader to pack frames directly into encoder-ready planar YUV:

- **8-bit NV12** (`rgba_to_nv12`) — 1.5 bytes/pixel (2.7× less readback bandwidth than RGBA); width is rounded down to a multiple of 4 and height to even.
- **10-bit P010** (`rgba_to_p010`) — 3 bytes/pixel from `Rgb10a2Unorm` for end-to-end HDR exports; even width and height.
- **Triple-buffered staging ring** — Uses 3 `MAP_READ` staging buffers and 3 reused host readback buffers, submitting render, compute conversion, and buffer copy in a single `queue.submit`. This introduces a 2-frame latency while letting GPU rendering, GPU-to-CPU copy, and CPU/HW encoding overlap. Always drain trailing frames at end-of-stream (`StitchSession::finish` handles this automatically).

<!-- visual:triple-buffer -->

## Async Sink Threads

`StitchSession` decouples rendering from encoding via `SinkDelivery::Threaded { queue_depth }` (default `queue_depth = 2` in `StitchJob`). Each sink runs on its own worker thread with a pre-allocated ring of `queue_depth + 1` recycled buffers.

- If an encoder falls behind rendering, the bounded queue blocks the render thread and records stalls in `TelemetrySnapshot` (`backpressure_stalls`, `backpressure_ms`).
- Non-blocking taps can use `SinkDelivery::Inline` to borrow readback slices without copying.

## Zero-Copy Decode

Where supported, hardware-decoded frames are imported directly as GPU textures without copying through host RAM. Unsupported topologies fall back to host staging automatically:

| Platform | Backend | Video Files | RTSP | 10-Bit | Notes |
| --- | --- | --- | --- | --- | --- |
| Linux (NVIDIA) | NVDEC → CUDA → Vulkan | 1–2 cameras (equal or mixed) | Batch only | Yes | CUDA device 0 |
| Linux (Intel / AMD) | VAAPI | Host transfer | Host transfer | No | CPU bounce; GPU `dmabuf` import not yet wired |
| Windows (NVIDIA / AMD / Intel) | D3D11VA → DX12 | Stereo (2 cameras) | Host fallback | Yes (stereo) | Mono falls back to host |
| macOS | VideoToolbox → Metal | Equal-size stereo | Host fallback | Yes (equal stereo) | Mono and mixed sizes fall back to host |
| NVIDIA Jetson | GStreamer NVMM → Vulkan | Via CUDA | Host / CUDA | No | Zero-copy live stereo camera capture |
| Raspberry Pi / Generic Linux | GStreamer / libcamera / V4L2 | Host CPU | Host CPU | No | 8-bit host path |

Pass `--no-zero-copy` on the CLI if you need host-memory frames (for example, when running CPU ONNX Runtime detection without TensorRT).

## Lookahead Memory Budgets

AI tracking lookahead buffers `N + 1` decoded frames ahead of the virtual camera so pans anticipate play smoothly. Rather than risking out-of-memory crashes on high-resolution or 10-bit footage, Reco enforces a hard admission budget before starting:

- **Discrete GPUs (Linux CUDA / Windows DXGI / Intel Mac):** Caps lookahead image memory at `70%` of total VRAM with a `512 MiB` free reserve.
- **Unified memory (Apple Silicon):** Caps against host memory headroom (`min(25% total, 50% available, available - 2 GiB)`) to prevent macOS memory-compressor thrashing.
- **Host-RAM lookahead:** Caps at `50%` of available RAM, respecting Linux cgroup memory limits.

If the requested `--lookahead` exceeds the available budget, Reco fails fast and reports the maximum duration that fits in memory rather than silently shortening lookahead.

## Telemetry & Profiling

- **Always-on telemetry:** `TelemetryCollector` records per-frame timings (`decode`, `upload`, `stitch`, `readback`, `submit`, `detection`, `tracking`) in a zero-allocation 256-frame ring buffer without GPU sync points. In `reco-gui`, expand **Export diagnostics** in the `Adjust` tab to see live FPS, p99 frame time, stage breakdown, and encoder backpressure.
- **Perfetto / Chrome traces:** Build `reco-cli` with `--features profiling` to emit `reco-trace.json` via `tracing-chrome`, viewable in [Perfetto UI](https://ui.perfetto.dev) or `chrome://tracing`:

```bash
cargo build --release -p reco-cli --features profiling
./target/release/reco stitch left.mp4 right.mp4 -c match.json -o out.mp4
```
