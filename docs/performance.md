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

Where supported, hardware-decoded frames are imported directly as GPU textures without copying through host RAM. Unsupported topologies fall back to host staging automatically. Inspect active GPU zero-copy readiness on any machine with `reco info --json`.

<!-- generated:decode_paths -->

- **Live camera capture** — NVIDIA Jetson uses GStreamer NVMM DMA-BUF zero-copy into Vulkan (and direct NVMM handoff to native TensorRT); Raspberry Pi and generic Linux GStreamer, `libcamera`, and V4L2 capture paths use host memory.

Pass `--no-zero-copy` on the CLI if you need host-memory frames (for example, when running NCNN detection, 90°/270° rotated cameras under `wgpu` detection, or bypassing GPU zero-copy decode while keeping hardware decode).

## Lookahead Memory Budgets

AI tracking lookahead buffers `N + 1` decoded frames ahead of the virtual camera so pans anticipate play smoothly. Reco bounds retained lookahead image storage (tested in `crates/reco-core/src/lookahead.rs` and `crates/reco-core/src/session/tests/lookahead.rs`), covering retained frame payloads rather than total process memory or driver overhead:

- **Discrete GPUs (Linux CUDA / Windows DXGI / Intel Mac):** Caps the native lookahead pool at `min(free - 512 MiB, 70% total)` VRAM when a VRAM query is available (falling back to allocation-time error handling if unavailable).
- **Unified memory (Apple Silicon):** Caps against both Metal's working-set headroom (`min(free - 512 MiB, 70% working set)`) and host memory headroom (`min(25% total, 50% available, available - 2 GiB)`).
- **Host-RAM lookahead:** Caps at `50%` of available RAM (respecting Linux cgroup memory limits) and charges retained frames as they enter the buffer (`crates/reco-io/src/lookahead.rs`, `crates/reco-core/src/session/run_loop.rs`).

When the retained-image allowance is exceeded, Reco fails with an error reporting the budget and maximum fitting frames rather than silently shortening lookahead.

## Telemetry & Profiling

- **Always-on telemetry:** `TelemetryCollector` records disjoint per-frame pipeline timings (`source_wait`, `upload`, `detection`, `tracking`, `stitch`, `readback`, `submit`, `sink_wait`) in a zero-allocation 256-frame ring buffer without GPU sync points; `StitchSession::telemetry_snapshot` combines those samples with per-sink worker statistics, fixed structural pipeline delay, bottleneck classification, and session health (`crates/reco-core/src/telemetry.rs`, `crates/reco-core/src/session/mod.rs`). In `reco-gui`, expand **Export diagnostics** in the `Adjust` tab to see live FPS, p99 frame time, stage breakdown, bottleneck, pipeline delay, health, and encoder backpressure.
- **Perfetto / Chrome traces:** Build `reco-cli` with `--features profiling` to emit `reco-trace.json` via `tracing-chrome`, viewable in [Perfetto UI](https://ui.perfetto.dev) or `chrome://tracing`:

```bash
cargo build --release -p reco-cli --features profiling
./target/release/reco stitch left.mp4 right.mp4 -c match.json -o out.mp4
```
