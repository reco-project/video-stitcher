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
- **Triple-buffered staging ring** — Uses 3 `MAP_READ` staging buffers with per-slot GPU submission tracking, submitting render, compute conversion, and buffer copy in a single `queue.submit`. Session delivery copies mapped staging bytes directly into pooled shared host buffers handed to sinks without an intermediate RAM copy, while waiting only for the oldest slot's submission. This introduces a 2-frame latency while letting GPU rendering, GPU-to-CPU copy, and CPU/HW encoding overlap. Always drain trailing frames at end-of-stream (`Session::finish` handles this automatically).

<!-- visual:triple-buffer -->

## Async Sink Threads

`Session` decouples rendering from encoding via `SinkDelivery::Threaded { queue_depth }` (default `queue_depth = 2` in `run_stitch_job`). Readback frames are wrapped in shared pooled buffers handed across one or more sink threads without copying and recycled automatically once the last consumer drops them.

- If an encoder falls behind rendering, the bounded queue blocks the render thread and records stalls in `TelemetrySnapshot` (`backpressure_stalls`, `backpressure_ms`).
- Non-blocking taps can use `SinkDelivery::Inline` to borrow readback slices without copying.

## Zero-Copy Decode

Where supported, hardware-decoded frames are imported directly as GPU textures without copying through host RAM. Unsupported topologies fall back to host staging automatically. Inspect active GPU zero-copy readiness on any machine with `reco info --json`.

<!-- generated:decode_paths -->

- **Live camera capture** — NVIDIA Jetson uses GStreamer NVMM DMA-BUF zero-copy into Vulkan (and direct NVMM handoff to native TensorRT); generic Linux GStreamer capture paths use host memory.

Pass `--no-zero-copy` on the CLI if you need host-memory frames (for example, when running NCNN detection, 90°/270° rotated cameras under `wgpu` detection, or bypassing GPU zero-copy decode while keeping hardware decode).

## Lookahead Memory Budgets

AI tracking lookahead buffers `N + 1` decoded frames ahead of the virtual camera so pans anticipate play smoothly. Reco bounds retained lookahead image storage (tested in `crates/reco-core/src/lookahead.rs` and `crates/reco-core/src/session/tests.rs`), covering retained frame payloads rather than total process memory or driver overhead:

- **Discrete GPUs (Linux CUDA / Windows DXGI / Intel Mac):** Caps GPU working-set headroom at `G = min(free - 512 MiB, 70% total)` VRAM and admits decoded lookahead pools up to `G - D` (where `D` is the estimated hardware decoder working set, probed from `AVHWFramesContext` when fixed-size).
- **Unified memory (Windows DX12 / Linux UMA):** Anchors the decoded-pool cap to physical host RAM (`min(25% total, 50% available)`) clamped against both GPU headroom (`G - D`) and host/commit headroom (`min(available - 1 GiB, commit_available - 512 MiB) - D`), failing closed if host RAM cannot be read.
- **Unified memory (Apple Silicon):** Caps against both Metal's working-set headroom (`G`) and Mach host memory headroom (`min(25% total, 50% available, available - 2 GiB)`), minus `D`.
- **Host-RAM lookahead:** Caps at `50%` of available RAM (respecting Linux cgroup memory limits) and charges retained frames as they enter the buffer (`crates/reco-io/src/lookahead.rs`, `crates/reco-core/src/session/run_loop.rs`).

Under the default `--lookahead-mode auto` policy, Reco selects the lowest-overhead execution mode that fits the available memory budgets (verified in `crates/reco-core/src/session/tests.rs` and `crates/reco-io/src/packet_ring.rs`):

1. **`in_memory`** — retains `N + 1` decoded frames in VRAM or host RAM for single-decode execution when the window fits within the retained-image allowance (after reserving active decoder working-set memory).
2. **`packet_ring`** — single-pass compressed packet ring on file sources: demuxes each recording once into refcounted compressed packets with a proportional host RAM high-water mark (`min(25% total, 50% available, commit headroom)` clamped by Linux cgroups and remaining UMA shared host headroom), runs a leading analysis cursor and a delayed render cursor without rewinding (stepping render in lockstep across discard runs and yielding mid-frame to drain render frames when the high-water mark is reached, with up to one packet per camera overshoot), and validates dual-cursor decoder + immediate staging headroom against `G` (and UMA host headroom, even when decoder reserve is zero) independently of `in_memory`'s decoded-pool fraction.
3. **`two_pass`** — offline seekable fallback (when not streaming to live RTMP egress): Pass 1 decodes with O(1) pixel memory to compute the lookahead trajectory, rewinds the source, and Pass 2 decodes for stitching and encoding.

Use `--lookahead-mode in-memory`, `--lookahead-mode packet-ring`, or `--lookahead-mode two-pass` to require a specific mode upfront. Live and non-seekable sources cannot rewind and fail upfront when single-pass budgets are exceeded rather than silently shortening lookahead. The active mode (`disabled`, `in_memory`, `packet_ring`, or `two_pass`) is reported in logs, `ExportReport`, and `ExportBenchmarkReport`.

## Telemetry & Profiling

- **Always-on telemetry:** `TelemetryCollector` records disjoint per-frame pipeline timings (`source_wait`, `upload`, `detection`, `tracking`, `stitch`, `readback`, `submit`, `sink_wait`) in a zero-allocation 256-frame ring buffer without GPU sync points; `Session::telemetry_snapshot` combines those samples with per-sink worker statistics, fixed structural pipeline delay, bottleneck classification, and session health (`crates/reco-core/src/telemetry.rs`, `crates/reco-core/src/session/mod.rs`). In `reco-gui`, expand **Export diagnostics** in the `Adjust` tab to see live FPS, p99 frame time, stage breakdown, bottleneck, pipeline delay, health, and encoder backpressure.
- **Perfetto / Chrome traces:** Build `reco-cli` with `--features profiling` to emit a Chrome/Perfetto trace (default `reco-trace.json`, override with `RECO_TRACE_PATH`) alongside normal log output, skipping capability queries like `reco info`. When the GPU supports hardware timestamp queries, the trace also records non-blocking pass durations (`gpu_stitch_ms`, `gpu_yuv_convert_ms`). Build `reco-gui` with `--features profiling` and set `RECO_TRACE_PATH` to capture opt-in GUI traces viewable in [Perfetto UI](https://ui.perfetto.dev) or `chrome://tracing`:

```bash
cargo build --release -p reco-cli --features profiling
RECO_TRACE_PATH=stitch-trace.json ./target/release/reco stitch left.mp4 right.mp4 -c match.json -o out.mp4
```
