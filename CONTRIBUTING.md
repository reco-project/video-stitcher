# Contributing to Reco Video Stitcher

Thank you for your interest in contributing! This document covers the process for contributing code, reporting issues, and the legal terms.

## Getting Started

1. Fork the repository
2. Clone your fork and create a branch: `git checkout -b feat/your-feature` or `fix/your-bug`
3. Install dependencies: Rust 1.92+ (workspace MSRV), FFmpeg development libraries, `pkg-config`, and `clang` (see [README.md](README.md#building))
4. Build: `cargo build`
5. Test: `cargo test --all`

## Development

Dev and test builds use `[profile.dev]` in [Cargo.toml](Cargo.toml) (`debug = "line-tables-only"` for workspace crates and `debug = false` for dependencies) to keep `target/debug` compact and linking fast while preserving `file:line` panic backtraces. Set `CARGO_PROFILE_DEV_DEBUG=2` when you need full debug info for workspace crates in a debugger.

### Before submitting

```bash
cargo fmt --all               # Format
cargo clippy --all-targets -- -D warnings   # Lint (zero warnings)
cargo test --all              # Tests
cargo doc --no-deps           # Documentation builds
```

### Branch naming

- `feat/short-description` for new features
- `fix/short-description` for bug fixes
- `refactor/short-description` for refactoring

### Commits

Write clear commit messages. Use conventional prefixes:
- `feat:` new feature
- `fix:` bug fix
- `refactor:` code restructuring
- `chore:` maintenance (deps, CI, docs)
- `perf:` performance improvement

### Pull requests

- One PR per feature/fix, targeting the `dev` branch
- PRs must pass Stage 1 CI in [`.github/workflows/rust.yml`](.github/workflows/rust.yml) (`check` for `fmt` + default `clippy`, `test`, `secrets`, plus path-filtered `deny`, `inference-fast`, and `ffmpeg-sdk`) and stay compatible with the extended feature-matrix, lavapipe GPU, wgpu-free boundary, and `RUSTDOCFLAGS="-D warnings"` rustdoc checks in [`.github/workflows/rust-extended.yml`](.github/workflows/rust-extended.yml) (run on pushes to `dev`/`main`, PRs to `main`, `workflow_dispatch`, and PRs labeled `ci-full`, with Stage 3 checks also running nightly)
- Squash merge to `dev`
- Reference the issue number: `Closes #123`

`main` is the stable branch: it only advances by merging `dev` at release milestones, and releases are tagged from it.

## Architecture

The project is a Cargo workspace with eight crates:

- **reco-interop** - OS/GPU hardware FFI (`GpuContext`, CUDA, Vulkan, DMA-BUF, Metal, D3D11)
- **reco-core** - GPU stitching engine and interactive pose control (library, no I/O deps)
- **reco-io** - FFmpeg/GStreamer backends
- **reco-detect** - AI detection (ORT, TensorRT, NCNN, CoreML)
- **reco-autocam** - AI camera control
- **reco-calibrate** - Stereo calibration
- **reco-cli** - CLI binary
- **reco-gui** - Slint desktop GUI

`reco-core` must remain a pure library with no I/O or OS hardware-FFI dependencies (declared in [`crates/reco-core/Cargo.toml`](crates/reco-core/Cargo.toml); its wgpu-free and FFI-free build boundaries alongside `reco-interop` are checked by `test-cpu-boundaries` in [`.github/workflows/rust-extended.yml`](.github/workflows/rust-extended.yml)). Detection, encoding, and camera backends live in their respective crates.

## Reporting Issues

- Use GitHub Issues
- Include: steps to reproduce, expected vs actual behavior, camera model, OS
- For performance issues: include frame count, resolution, GPU model, fps numbers

## Contributor License Agreement

By submitting a pull request, you agree to the following terms:

1. You grant Mohamed Taha GUELZIM (the project maintainer) a perpetual, worldwide, non-exclusive, royalty-free, irrevocable license to use, reproduce, modify, distribute, sublicense, and relicense your contribution in any form, including under proprietary licenses.

2. You represent that you have the right to grant this license and that your contribution is your original work.

3. This agreement allows the maintainer to offer the software under dual licensing (AGPL-3.0 for open source, commercial license for proprietary use) without requiring further permission from contributors.

4. Your contribution remains attributed to you in the git history.

By opening a pull request, you acknowledge that you have read and agree to these terms.

## License

This project is licensed under [AGPL-3.0](LICENSE).
