# reco-detect

Detection backends behind `reco_core::detect::detector::Detector`.

## What it owns

- **CpuYoloDetector** — ORT CPU execution provider (and DirectML EP on Windows when neither `cuda` nor `tensorrt` is compiled in), ONNX models with built-in NMS; pairs with `WgpuPreprocessingDetector` in `reco-autocam` for GPU-resident NV12/P010 frames.
- **OrtGpuDetector** — ORT with CUDA / TensorRT EP, CUDA-resident NV12/P010 input via the NVDEC zero-copy path. Fused CUDA PTX preprocessing (NV12/P010 color conversion, letterboxing, and CHW normalization) runs on the GPU.
- **MetalYoloDetector** — Native CoreML (`.mlmodelc`, calling Apple CoreML directly) or ORT (`.onnx`, using CoreML EP when built with `coreml`), `CVPixelBuffer` zero-copy import, Metal compute preprocess.
- **NcnnYoloDetector** — NCNN CPU backend for host-memory YUV420P/NV12 frames. One model handles different camera dimensions with aspect-preserving letterboxing. The model contract is documented on `NcnnYoloDetector::new`; [runtime tests](src/detectors/ncnn/tests.rs) cover placement, coordinate recovery and error paths.
- **TrtGpuDetector** — Native TensorRT `.engine` runtime. Accepts supported CUDA-resident or Jetson NVMM frames (or CPU frames uploaded to the GPU), using the shared fused CUDA PTX preprocessing kernels.

## Features

| Feature | Backend | Notes |
|---|---|---|
| `ort` (default) | ORT CPU EP; also compiles DirectML EP on Windows (active unless `cuda` or `tensorrt` is enabled) and native CoreML `.mlmodelc` on macOS | default for most desktop builds (`src/catalog.rs`) |
| `cuda` | CUDA EP via ORT | requires CUDA 12 + ORT; excludes DirectML EP |
| `tensorrt` | TensorRT EP via ORT | requires TensorRT 10; excludes DirectML EP |
| `tensorrt-native` | Native TRT (no ORT) | Jetson, avoids ORT glibc pin |
| `coreml` | CoreML EP via ORT (`.onnx`) | macOS only (separate from native CoreML `.mlmodelc`) |
| `directml` | DirectML EP via ORT | Windows only (already enabled by `ort` on Windows; inactive with `cuda`/`tensorrt`) |
| `ncnn` | NCNN runtime | mobile / embedded |
| `load-dynamic` | ORT dylib at runtime | avoids linking `libonnxruntime` statically |
| `profiling` | Tracing spans | forwards `reco-core/profiling` |

## Build

```bash
cargo build -p reco-detect
cargo build -p reco-detect --features tensorrt-native   # Jetson
cargo build -p reco-detect --features ort,cuda,tensorrt # desktop NVIDIA
NCNN_DIR=/path/to/ncnn cargo build -p reco-detect --no-default-features --features ncnn
```

reco-detect is a backend library; detector selection lives in `reco_autocam::setup_autocam`.

`NCNN_DIR` is the install prefix containing `lib/libncnn.a`. The Linux NCNN build links the C++ and GNU OpenMP runtimes; build NCNN with its C API, pixel operations and file/string support enabled. The `gpu-backends` job in [`.github/workflows/rust-extended.yml`](../../.github/workflows/rust-extended.yml) builds a pinned CPU runtime and runs generated-model regressions under Valgrind without downloading detector weights. NCNN does not accept GPU-resident frames; autocam setup rejects that combination instead of silently omitting inference.
