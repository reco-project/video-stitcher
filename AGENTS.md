# Reco Video Stitcher

Open-source GPU-accelerated panoramic sports camera software.

## Project status

Active release work lives in GitHub issues, PRs, and milestones, not in this
file - check there for the current focus. For the latest stable version and
changelog, see the [GitHub Releases page](https://github.com/reco-project/video-stitcher/releases).
Per-crate consumer pain is logged in each crate's `FRICTION.md`
(e.g. `crates/reco-gui/FRICTION.md`).

**Rule: document friction, don't work around it.** A reco-core API gap that a
consumer would otherwise hack around gets a `FRICTION.md` entry, not a
consumer-side workaround.

## Architecture (Rust + wgpu)

- `crates/reco-interop/` — Thin OS/GPU hardware FFI crate (`GpuContext`, native surface handles, CUDA/Vulkan/DMA-BUF/Metal/D3D11 interop; wgpu-free with `--no-default-features`)
- `crates/reco-core/` — GPU stitching engine and interactive pose control (library crate, no I/O deps)
- `crates/reco-cli/` — CLI binary (`reco stitch`, `reco info`, `reco calibrate`, `reco preview`, plus `reco camera` behind `--features gstreamer`)
- `crates/reco-io/` — Pluggable I/O backends (FFmpeg decode/encode, GStreamer)
- `crates/reco-detect/` — AI detection backends (ORT CPU/GPU, TensorRT, NCNN, CoreML/Metal)
- `crates/reco-autocam/` — AI camera control (trackers, panners, ROI filtering)
- `crates/reco-calibrate/` — Stereo camera calibration from pixel overlap
- `crates/reco-gui/` — Slint GUI consumer (wgpu zero-copy preview)

## Key commands

```bash
cargo build                   # Build all crates
cargo test --all              # Run all tests
cargo clippy --all-targets -- -D warnings   # Lint
cargo fmt --all -- --check    # Format check
cargo fmt --all               # Auto-format
cargo doc --no-deps --open    # Generate and open docs
cargo run -p reco-cli -- info # Show GPU info
cargo run -p reco-cli -- stitch left.mp4 right.mp4 -c match.json -o out.mp4
cargo run -p reco-cli -- stitch panorama.mp4 -c cylinder.json -o out.mp4   # mono (cylinder projection)
cargo run -p reco-cli -- preview left.mp4 right.mp4 -c match.json
cargo run --release -p reco-cli --features profiling -- stitch left.mp4 right.mp4 -c match.json -o out.mp4 --max-frames 300  # Profile 300 frames → reco-trace.json (open in ui.perfetto.dev)
```

## Build & contributing

- Build prerequisites (Rust version, FFmpeg development libraries, clang,
  pkg-config) and the feature-flag matrix: see [README.md](README.md).
- Contribution conventions (branch naming, PR template, CLA): see
  [CONTRIBUTING.md](CONTRIBUTING.md).

## Code standards

- `rustfmt` formatting (config in `rustfmt.toml`)
- `clippy` linting with `-D warnings` (zero warnings policy)
- Doc comments (`///`) on all public items
- Module-level docs (`//!`) explaining purpose
- Tests in each module (`#[cfg(test)] mod tests`)
- All PRs must pass CI's Stage 1 gate (`.github/workflows/rust.yml`, triggered
  on pushes/PRs to `main`/`dev` and `workflow_dispatch`: `check` running `fmt`
  and default-feature `clippy --workspace --all-targets -- -D warnings`, `test`,
  `secrets`, plus path-filtered `deny`, `inference-fast`, and `ffmpeg-sdk`) and
  stay clean across the extended CI matrix (`.github/workflows/rust-extended.yml`,
  Stage 2 on pushes to `dev`/`main`, PRs targeting `main`, `workflow_dispatch`,
  and PRs labeled `ci-full`; Stage 3 also nightly): `feature-matrix-lint`
  clippy `-D warnings` across selected feature lanes (`profiling`, `gstreamer`,
  `load-dynamic`, `reco-gui --features automation`,
  `--no-default-features`, and isolated wgpu-free / control-only crate builds),
  lavapipe GPU tests (`test-gpu`), wgpu-free dependency-boundary checks
  (`test-cpu-boundaries`), and rustdoc under `RUSTDOCFLAGS="-D warnings"`
  (`doc`). Feature-gated code compiles in specific lanes - skipping a lane ships
  code no compiler ever saw. Run the relevant matrix lanes locally before pushing.
- Keep commit messages and PR descriptions short and scannable (a few terse
  bullets covering what changed + why, plus verification), with no filler,
  prose walls, or marketing tone
- `profiling` feature: opt-in `tracing` + `tracing-chrome` instrumentation (zero-cost when off)

## Context
- Public open-source project (AGPL-3.0) with a growing community and forum
- Users include football clubs, amateur sports teams — prioritize UX clarity
- Open alternative to proprietary sports camera solutions
- Targets: desktop (Win/macOS/Linux), NVIDIA Jetson, cloud, mobile

## When writing code
- Production-grade: handle errors, validate inputs at API boundaries
- Cross-platform (Windows/macOS/Linux) — avoid platform-specific assumptions
- Performance matters: this processes video frames in real time
- Modular: reco-core must be usable as a standalone Rust crate
- Explicit over implicit: no hidden defaults, no magic
- Pre-1.0: prefer clean API and file-format changes over backward compatibility. Do not retain deprecated APIs, compatibility aliases, shims, or legacy serialized names solely to support older versions. Update affected consumers, tests, and documentation together; do not introduce unrelated breaking changes.
- The calibration document is the engine: runtime objects derive from it,
  never the reverse, and there is no second copy to keep in sync
- Docs that claim something is enforced, gated, or covered must point at
  the artifact that enforces it (test, CI lane, validation) - otherwise
  the claim does not ship
- Keep docs and comments durable: write markdown docs at the contract and
  architecture level (see `docs/README.md`), avoiding volatile internal symbol
  lists, line numbers, or prose that duplicates code. Code comments explain
  why (invariants, math, `SAFETY`, platform quirks), not what; update or delete
  affected comments and READMEs in the same PR when refactoring.
- Public items need a living consumer: speculative API surface gets cut,
  not kept for later
- Verify changes actually run - exercise the binary or tests, not just `cargo check`
- Bugs require a deterministic reproduction before a fix; quality and performance claims require measurement first.
