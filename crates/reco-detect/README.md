# reco-detect

Portable inference sessions (`InferenceSession`) and object-detection / framing backends behind `reco_core::detect`.

## What it owns

- **Portable `InferenceSession` runtimes:**
  - `OrtSession` (`ort` feature): multi-tensor ONNX Runtime (`F32`, `F16`, `U8`, `I32`, `I64`), Windows DXGI adapter-matched DirectML, CUDA/TensorRT EPs, and dynamic ORT plugin EPs.
  - `CoreMlSession` (`coreml` feature, macOS/iOS): standalone native Apple CoreML with dynamic `MLModelDescription` inspection, cached `.mlpackage` compilation, and selectable `MLComputeUnits`.
  - `CoreAiSession` (`coreai` opt-in feature, macOS 27+ / iOS 27+): standalone native Apple Core AI via weak-linked Swift bridge for `.aimodel`/`.aimodelc` bundles, with sibling CoreML fallback on macOS 15-26.
  - `TrtSession` (`tensorrt-native` feature): direct multi-tensor TensorRT `.engine` execution on nonblocking CUDA streams without ORT.
  - `NcnnSession` (`ncnn` feature): lightweight NCNN CPU runtime without ORT or `wgpu`.
- **Composable detection & preprocessing:**
  - `SessionDetector` + `DetectorHead` (`YoloEndToEnd`, `YoloRawNms`, `RfDetr`) backed by any `InferenceSession`, `CpuPreprocessor`, or `WgpuPreprocessor` (respecting `YuvColor`, BT.601/BT.709/BT.2020, full/limited range, and P010).
  - Zero-copy GPU fast paths: `OrtGpuDetector` (CUDA NV12/P010), `TrtGpuDetector` (CUDA/NVMM), `MetalYoloDetector` (macOS `CVPixelBuffer` -> Metal -> CoreML/ORT), `CpuYoloDetector`, and `NcnnYoloDetector`.

## Features

| Feature | Backend | Notes |
|---|---|---|
| `gpu` (default) | `wgpu` compute preprocessing + GPU interop | omit via `--no-default-features` for pure CPU / wgpu-free builds |
| `ort` (default) | ONNX Runtime CPU + DirectML on Windows (when `cuda`/`tensorrt` off) + plugin EPs | works without `gpu` (`--no-default-features --features ort`) |
| `coreml` (default) | Standalone native Apple CoreML (`.mlmodelc`, `.mlpackage`) | macOS/iOS only; decoupled from `ort` |
| `coreai` | Native Apple Core AI (`.aimodel`, `.aimodelc`) | opt-in; macOS 27+ / iOS 27+ via weak-linked Swift bridge, falls back to CoreML on macOS 15-26 |
| `cuda` | CUDA EP via ORT | requires CUDA 12 + ORT; excludes DirectML EP |
| `tensorrt` | TensorRT EP via ORT | requires TensorRT 10; excludes DirectML EP |
| `tensorrt-native` | Native TensorRT (no ORT) | Jetson / desktop NVIDIA, avoids ORT glibc pin |
| `directml` | DirectML EP via ORT | Windows only (inactive with `cuda`/`tensorrt`) |
| `ncnn` | NCNN CPU runtime | ARM / Raspberry Pi 5 / mobile / embedded |
| `load-dynamic` | Dynamic ORT dylib loading | avoids linking `libonnxruntime` statically |
| `profiling` | Tracing spans | forwards `reco-core/profiling` |

## Build

```bash
cargo build -p reco-detect
cargo build -p reco-detect --no-default-features --features ort         # wgpu-free ORT
cargo build -p reco-detect --no-default-features --features coreml      # standalone CoreML on macOS
cargo build -p reco-detect --no-default-features --features tensorrt-native # Jetson
cargo build -p reco-detect --features ort,cuda,tensorrt                 # desktop NVIDIA
NCNN_DIR=/path/to/ncnn cargo build -p reco-detect --no-default-features --features ncnn
```

`NCNN_DIR` is the install prefix containing `lib/libncnn.a`. Linux links `stdc++` and `gomp`; macOS links `c++`. The `gpu-backends` job in [`.github/workflows/rust-extended.yml`](../../.github/workflows/rust-extended.yml) builds a pinned NCNN runtime and runs generated-model regressions under Valgrind without downloading weights.
