# Detection consumer API friction

## Source colour range is absent from detector inputs

`reco_core::detect::detector` carries image layout, dimensions and residency, but `YuvView` and wgpu inputs do not carry the source's full/limited colour range. Rendering receives that information separately; Metal can derive it from the retained pixel buffer's native format. Other detector paths cannot consistently interpret limited-range YUV without assuming a range or maintaining a second configuration owner. The input contract needs to retain the source colour interpretation through the existing zero-copy paths. Matrix and resize differences between preprocessing implementations are separate backend correctness concerns, not a reason to duplicate source metadata in consumers.

## CUDA kernel launches lack nonblocking stream selection

`reco_core::interop::cuda::CudaKernel::launch` submits every PTX kernel to the legacy default CUDA stream (`null`), and `cuda_synchronize` calls `cuCtxSynchronize` across the whole context. Both `OrtGpuDetector` and `TrtGpuDetector` (now sharing the fused PTX kernels instead of NPP's dedicated nonblocking `libcudart` stream) therefore serialize preprocessing against concurrent NVDEC decode work instead of running on a nonblocking preprocessing stream with stream-scoped synchronization. `reco_core::interop::cuda` needs a stream handle / nonblocking stream creation, stream-parameterized `CudaKernel::launch`, and stream-scoped synchronization so CUDA detection backends can overlap preprocessing with decode without consumer-side runtime FFI workarounds.
