# reco-interop

Thin OS and GPU hardware interop layer for Reco.

## Module structure

```
src/
  format.rs     - Pure-Rust pixel format and YCbCr metadata POD types (GpuPixelFormat, YuvColor, YuvMatrix, YuvSampleFormat)
  gpu.rs        - wgpu GpuContext initialization, Vulkan DMA-BUF ext negotiation, platform VRAM/Mach VM queries, wait_for_reads
  cuda.rs       - CudaNv12Frame descriptor (always available on Linux/Windows) + dynamic CUDA driver API loader and PTX kernel launch (`gpu`)
  cuda_lease.rs - Double-buffered exclusive leases for Linux CUDA/Vulkan shared surfaces (`gpu`, Linux)
  vulkan.rs     - Linux CUDA <-> Vulkan external-memory texture import (`gpu`, Linux)
  dmabuf.rs     - Linux DMA-BUF descriptors (always available on Linux) + Vulkan DRM-modifier/NVMM import and cache (`gpu`, Linux)
  metal.rs      - Apple VideoToolbox CVPixelBuffer retention and CVMetalTextureCache wgpu import (`gpu`, macOS/iOS)
  d3d11.rs      - Windows D3D11VA frame handle and D3D11 -> DX12 shared staging pool (`gpu`, Windows)
```

## Build

```bash
cargo build -p reco-interop
cargo test -p reco-interop
cargo test -p reco-interop --no-default-features  # wgpu-free, FFI-free POD descriptors only
```

Disabling the default `gpu` feature omits `wgpu` and all OS FFI dependencies (`ash`, `crossbeam-channel`, `libc`, `libloading`, `windows`, `metal`, `foreign-types`), keeping only pure-Rust format and native frame descriptor types for CPU-only builds. This boundary is checked by `test-cpu-boundaries` in [`.github/workflows/rust-extended.yml`](../../.github/workflows/rust-extended.yml).
