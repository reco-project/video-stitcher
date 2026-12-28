//! Dynamic CUDA Driver API loader, memory/copy wrappers, and PTX kernel launch.

use std::ffi::c_void;
use std::sync::OnceLock;
use thiserror::Error;

/// Errors from CUDA interop.
#[derive(Debug, Error)]
pub enum CudaInteropError {
    /// CUDA runtime not available (driver not installed).
    #[error("CUDA not available: {0}")]
    NotAvailable(String),

    /// CUDA API call returned an error.
    #[error("CUDA error {code} in {function}")]
    CudaError {
        /// CUDA driver entry point that returned the non-zero status.
        function: &'static str,
        /// Raw `CUresult` error code.
        code: i32,
    },

    /// Vulkan interop failed.
    #[error("Vulkan interop: {0}")]
    VulkanError(String),

    /// The wgpu backend is not Vulkan (interop requires Vulkan).
    #[error("CUDA interop requires the Vulkan backend")]
    NotVulkan,

    /// CUDA allocation, decode and Vulkan rendering selected different devices.
    #[error("CUDA interop requires the renderer and current CUDA device to match CUDA device 0")]
    DeviceMismatch,

    /// Caller supplied an invalid host buffer, pitch, or kernel argument.
    #[error("invalid CUDA argument: {0}")]
    InvalidArgument(String),
}

// ── CUDA types ──────────────────────────────────────────────────────

/// CUDA device pointer (64-bit).
pub type CUdeviceptr = u64;

type CUdevice = i32;
type CUresult = i32;

const CUDA_SUCCESS: CUresult = 0;

/// Memory types for cuMemcpy2D.
const CU_MEMORYTYPE_HOST: u32 = 1;
const CU_MEMORYTYPE_DEVICE: u32 = 2;

/// Stream creation flag for streams that do not synchronize with the legacy default stream.
const CU_STREAM_NON_BLOCKING: u32 = 0x1;

/// CUDA UUID (16 bytes, matching Vulkan's device UUID).
#[repr(C)]
#[derive(Clone, Copy)]
struct CUuuid {
    bytes: [u8; 16],
}

/// 2D memory copy descriptor.
#[repr(C)]
#[derive(Clone)]
struct CudaMemcpy2D {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: u32,
    src_host: *const c_void,
    src_device: CUdeviceptr,
    src_array: *const c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: u32,
    dst_host: *mut c_void,
    dst_device: CUdeviceptr,
    dst_array: *const c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

/// Opaque external memory handle for cross-API sharing.
#[cfg(target_os = "linux")]
type CUexternalMemory = *mut c_void;

/// Handle descriptor for importing external memory into CUDA.
#[cfg(target_os = "linux")]
#[repr(C)]
struct CudaExternalMemoryHandleDesc {
    handle_type: u32,
    handle: CudaExternalMemoryHandle,
    size: u64,
    flags: u32,
    _reserved: [u32; 16],
}

/// Retains the CUDA handle union's C layout, including on Linux.
#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct CudaExternalMemoryWin32Handle {
    handle: *mut c_void,
    name: *const c_void,
}

#[cfg(target_os = "linux")]
#[repr(C)]
union CudaExternalMemoryHandle {
    fd: i32,
    win32: CudaExternalMemoryWin32Handle,
}

/// Buffer descriptor for mapping a region of external memory.
#[cfg(target_os = "linux")]
#[repr(C)]
struct CudaExternalMemoryBufferDesc {
    offset: u64,
    size: u64,
    flags: u32,
    _reserved: [u32; 16],
}

// ── Dynamic loader ──────────────────────────────────────────────────

/// Opaque CUDA context handle.
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;

/// Dynamically loaded CUDA functions.
///
/// Loaded once from `libcuda.so.1` (Linux) or `nvcuda.dll` (Windows).
/// Only the functions needed for memory, kernels and interop are loaded.
struct CudaFunctions {
    _lib_cuda: libloading::Library,
    _lib_cudart: Option<libloading::Library>,

    // Device management
    cuda_get_device: unsafe extern "C" fn(*mut CUdevice) -> CUresult,
    cu_device_get_uuid: unsafe extern "C" fn(*mut CUuuid, CUdevice) -> CUresult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
    cu_stream_create: unsafe extern "C" fn(*mut CUstream, u32) -> CUresult,
    cu_stream_destroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,

    // Context management
    cu_init: unsafe extern "C" fn(u32) -> CUresult,
    cu_device_get: unsafe extern "C" fn(*mut CUdevice, i32) -> CUresult,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    cu_ctx_get_current: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    cu_ctx_push_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    cu_ctx_pop_current: unsafe extern "C" fn(*mut CUcontext) -> CUresult,

    // 2D copy
    cu_memcpy_2d_v2: unsafe extern "C" fn(*const CudaMemcpy2D) -> CUresult,
    cu_memcpy_2d_async_v2: unsafe extern "C" fn(*const CudaMemcpy2D, CUstream) -> CUresult,

    // Device memory management
    cu_mem_alloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cu_mem_free_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cu_memcpy_dtoh_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cu_memset_d8_v2: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    cu_mem_get_info_v2: unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult,

    // External memory imported from the rendering API.
    #[cfg(target_os = "linux")]
    cu_import_external_memory: unsafe extern "C" fn(
        *mut CUexternalMemory,
        *const CudaExternalMemoryHandleDesc,
    ) -> CUresult,
    #[cfg(target_os = "linux")]
    cu_external_memory_get_mapped_buffer: unsafe extern "C" fn(
        *mut CUdeviceptr,
        CUexternalMemory,
        *const CudaExternalMemoryBufferDesc,
    ) -> CUresult,
    #[cfg(target_os = "linux")]
    cu_destroy_external_memory: unsafe extern "C" fn(CUexternalMemory) -> CUresult,

    // Module / kernel launch
    cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    cu_module_unload: unsafe extern "C" fn(CUmodule) -> CUresult,
    cu_module_get_function:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const std::ffi::c_char) -> CUresult,
    cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
}

// SAFETY: CudaFunctions contains function pointers and a library handle.
// The library remains loaded for the process lifetime (via OnceLock),
// so function pointers remain valid. CUDA calls are synchronized via
// cuCtxSynchronize.
unsafe impl Send for CudaFunctions {}
unsafe impl Sync for CudaFunctions {}

/// Global CUDA function table, loaded once.
static CUDA: OnceLock<Result<CudaFunctions, String>> = OnceLock::new();

impl CudaFunctions {
    /// Try to load CUDA libraries and resolve symbols.
    fn load() -> Result<Self, String> {
        unsafe {
            // Load the CUDA driver API library
            #[cfg(target_os = "linux")]
            let lib_cuda = libloading::Library::new("libcuda.so.1")
                .map_err(|e| format!("Failed to load libcuda.so.1: {e}"))?;
            #[cfg(target_os = "windows")]
            let lib_cuda = libloading::Library::new("nvcuda.dll")
                .map_err(|e| format!("Failed to load nvcuda.dll: {e}"))?;

            // Optionally load cudart for cudaGetDevice
            #[cfg(target_os = "linux")]
            let lib_cudart = libloading::Library::new("libcudart.so")
                .ok()
                .or_else(|| libloading::Library::new("libcudart.so.12").ok())
                .or_else(|| libloading::Library::new("libcudart.so.11").ok());
            #[cfg(target_os = "windows")]
            let lib_cudart = {
                // Try various cudart versions
                (0..=20)
                    .rev()
                    .find_map(|v| libloading::Library::new(format!("cudart64_{v}0.dll")).ok())
            };

            // Resolve cudaGetDevice from cudart (or fall back to cuCtxGetDevice)
            let cuda_get_device = if let Some(ref cudart) = lib_cudart {
                *cudart
                    .get::<unsafe extern "C" fn(*mut CUdevice) -> CUresult>(b"cudaGetDevice\0")
                    .map_err(|e| format!("cudaGetDevice: {e}"))?
            } else {
                *lib_cuda
                    .get::<unsafe extern "C" fn(*mut CUdevice) -> CUresult>(b"cuCtxGetDevice\0")
                    .map_err(|e| format!("cuCtxGetDevice: {e}"))?
            };

            macro_rules! load_sym {
                ($lib:expr, $name:literal) => {
                    *$lib
                        .get(concat!($name, "\0").as_bytes())
                        .map_err(|e| format!(concat!($name, ": {}"), e))?
                };
            }

            Ok(CudaFunctions {
                cuda_get_device,
                cu_device_get_uuid: load_sym!(lib_cuda, "cuDeviceGetUuid"),
                cu_ctx_synchronize: load_sym!(lib_cuda, "cuCtxSynchronize"),
                cu_stream_create: load_sym!(lib_cuda, "cuStreamCreate"),
                cu_stream_destroy_v2: load_sym!(lib_cuda, "cuStreamDestroy_v2"),
                cu_stream_synchronize: load_sym!(lib_cuda, "cuStreamSynchronize"),
                cu_init: load_sym!(lib_cuda, "cuInit"),
                cu_device_get: load_sym!(lib_cuda, "cuDeviceGet"),
                cu_device_primary_ctx_retain: load_sym!(lib_cuda, "cuDevicePrimaryCtxRetain"),
                cu_ctx_get_current: load_sym!(lib_cuda, "cuCtxGetCurrent"),
                cu_ctx_set_current: load_sym!(lib_cuda, "cuCtxSetCurrent"),
                cu_ctx_push_current: load_sym!(lib_cuda, "cuCtxPushCurrent_v2"),
                cu_ctx_pop_current: load_sym!(lib_cuda, "cuCtxPopCurrent_v2"),
                cu_memcpy_2d_v2: load_sym!(lib_cuda, "cuMemcpy2D_v2"),
                cu_memcpy_2d_async_v2: load_sym!(lib_cuda, "cuMemcpy2DAsync_v2"),
                cu_mem_alloc_v2: load_sym!(lib_cuda, "cuMemAlloc_v2"),
                cu_mem_free_v2: load_sym!(lib_cuda, "cuMemFree_v2"),
                cu_mem_get_info_v2: load_sym!(lib_cuda, "cuMemGetInfo_v2"),
                cu_memcpy_dtoh_v2: load_sym!(lib_cuda, "cuMemcpyDtoH_v2"),
                cu_memset_d8_v2: load_sym!(lib_cuda, "cuMemsetD8_v2"),
                #[cfg(target_os = "linux")]
                cu_import_external_memory: load_sym!(lib_cuda, "cuImportExternalMemory"),
                #[cfg(target_os = "linux")]
                cu_external_memory_get_mapped_buffer: load_sym!(
                    lib_cuda,
                    "cuExternalMemoryGetMappedBuffer"
                ),
                #[cfg(target_os = "linux")]
                cu_destroy_external_memory: load_sym!(lib_cuda, "cuDestroyExternalMemory"),
                cu_module_load_data: load_sym!(lib_cuda, "cuModuleLoadData"),
                cu_module_unload: load_sym!(lib_cuda, "cuModuleUnload"),
                cu_module_get_function: load_sym!(lib_cuda, "cuModuleGetFunction"),
                cu_launch_kernel: load_sym!(lib_cuda, "cuLaunchKernel"),
                _lib_cuda: lib_cuda,
                _lib_cudart: lib_cudart,
            })
        }
    }
}

/// Get the global CUDA function table, loading it on first call.
fn cuda() -> Result<&'static CudaFunctions, CudaInteropError> {
    CUDA.get_or_init(CudaFunctions::load)
        .as_ref()
        .map_err(|e| CudaInteropError::NotAvailable(e.clone()))
}

/// Check a CUDA return code and convert to our error type.
fn check_cuda(function: &'static str, result: CUresult) -> Result<(), CudaInteropError> {
    if result == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaInteropError::CudaError {
            function,
            code: result,
        })
    }
}

// ── Public API ──────────────────────────────────────────────────────

/// Check if CUDA is available on this system.
///
/// Returns `true` if `libcuda.so.1` (or `nvcuda.dll`) can be loaded
/// and the required driver symbols are present.
pub fn is_cuda_available() -> bool {
    cuda().is_ok()
}

/// Persistent CUDA mapping of Vulkan-owned, dedicated linear image memory.
#[cfg(target_os = "linux")]
pub(crate) struct CudaImageMemory {
    ext_mem: CUexternalMemory,
    context: CUcontext,
    pub device_ptr: CUdeviceptr,
}

#[cfg(target_os = "linux")]
impl CudaImageMemory {
    pub(crate) fn import(fd: std::os::fd::OwnedFd, size: u64) -> Result<Self, CudaInteropError> {
        use std::os::fd::{AsRawFd, IntoRawFd};
        let cuda = cuda()?;
        cuda_ensure_context()?;
        let mut context = std::ptr::null_mut();
        unsafe {
            check_cuda("cuCtxGetCurrent", (cuda.cu_ctx_get_current)(&mut context))?;
        }
        let desc = CudaExternalMemoryHandleDesc {
            handle_type: 1, // CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD
            handle: CudaExternalMemoryHandle { fd: fd.as_raw_fd() },
            size,
            flags: 1, // CUDA_EXTERNAL_MEMORY_DEDICATED
            _reserved: [0; 16],
        };
        let mut ext_mem = std::ptr::null_mut();
        unsafe {
            check_cuda(
                "cuImportExternalMemory",
                (cuda.cu_import_external_memory)(&mut ext_mem, &desc),
            )?;
        }
        // CUDA consumes the descriptor only on successful import.
        let _ = fd.into_raw_fd();
        let mut memory = Self {
            ext_mem,
            context,
            device_ptr: 0,
        };
        let buffer = CudaExternalMemoryBufferDesc {
            offset: 0,
            size,
            flags: 0,
            _reserved: [0; 16],
        };
        unsafe {
            check_cuda(
                "cuExternalMemoryGetMappedBuffer",
                (cuda.cu_external_memory_get_mapped_buffer)(
                    &mut memory.device_ptr,
                    memory.ext_mem,
                    &buffer,
                ),
            )?;
        }
        Ok(memory)
    }
}

// The mapping is persistent and handles are only mutated during exclusive drop.
// Users synchronize CUDA and Vulkan before reuse; drop restores its own context.
#[cfg(target_os = "linux")]
unsafe impl Send for CudaImageMemory {}
#[cfg(target_os = "linux")]
unsafe impl Sync for CudaImageMemory {}

#[cfg(target_os = "linux")]
impl Drop for CudaImageMemory {
    fn drop(&mut self) {
        let Ok(cuda) = cuda() else {
            return;
        };
        unsafe {
            // wgpu can retire a texture on a different thread. Use the mapping's
            // context without replacing that thread's current CUDA context.
            let result = (cuda.cu_ctx_push_current)(self.context);
            if result != CUDA_SUCCESS {
                log::warn!("CUDA image mapping cleanup context failed: {result}");
                return;
            }
            if self.device_ptr != 0 {
                let result = (cuda.cu_mem_free_v2)(self.device_ptr);
                if result != CUDA_SUCCESS {
                    log::warn!("cuMemFree(image) failed: {result}");
                }
            }
            let result = (cuda.cu_destroy_external_memory)(self.ext_mem);
            if result != CUDA_SUCCESS {
                log::warn!("cuDestroyExternalMemory(image) failed: {result}");
            }
            let mut context = std::ptr::null_mut();
            let result = (cuda.cu_ctx_pop_current)(&mut context);
            if result != CUDA_SUCCESS {
                log::warn!("CUDA image mapping cleanup context restore failed: {result}");
            }
        }
    }
}

/// Get the UUID of the current CUDA device.
///
/// Used to match the CUDA device with the Vulkan physical device,
/// ensuring the shared memory is on the correct GPU.
pub fn get_cuda_device_uuid() -> Result<[u8; 16], CudaInteropError> {
    cuda_ensure_context()?;
    let cuda = cuda()?;
    unsafe {
        let mut device: CUdevice = 0;
        check_cuda("cudaGetDevice", (cuda.cuda_get_device)(&mut device))?;

        let mut uuid = CUuuid { bytes: [0; 16] };
        check_cuda(
            "cuDeviceGetUuid",
            (cuda.cu_device_get_uuid)(&mut uuid, device),
        )?;

        Ok(uuid.bytes)
    }
}

/// Device selected by decoders that request the default CUDA device.
#[cfg(target_os = "linux")]
pub(crate) fn default_cuda_device_uuid() -> Result<[u8; 16], CudaInteropError> {
    let cuda = cuda()?;
    unsafe {
        check_cuda("cuInit", (cuda.cu_init)(0))?;
        let mut device = 0;
        check_cuda("cuDeviceGet", (cuda.cu_device_get)(&mut device, 0))?;
        let mut uuid = CUuuid { bytes: [0; 16] };
        check_cuda(
            "cuDeviceGetUuid",
            (cuda.cu_device_get_uuid)(&mut uuid, device),
        )?;
        Ok(uuid.bytes)
    }
}

/// RAII guard that pushes CUDA device 0's retained primary context onto the
/// calling thread's CUDA context stack and restores the previous context on
/// drop.
///
/// `!Send` and `!Sync` because CUDA context stacks are thread-local.
pub struct CudaContextGuard {
    _not_send_sync: std::marker::PhantomData<*const ()>,
}

impl CudaContextGuard {
    /// Push CUDA device 0's retained primary context onto the calling thread's
    /// context stack, restoring the previous context when the guard drops.
    ///
    /// Use this when calling CUDA driver/runtime APIs (such as `cudaMalloc`,
    /// TensorRT, or ONNX Runtime) that must share the exact device 0 primary
    /// context owned by [`CudaStream`] and [`CudaKernel`], even if another CUDA
    /// context is already active on the thread.
    pub fn push_primary() -> Result<Self, CudaInteropError> {
        let cuda = cuda()?;
        let context = retain_primary_context(cuda)?;
        // SAFETY: `context` is CUDA device 0's process-wide retained primary
        // context. `Drop` pops this exact stack frame on the same thread
        // because `Self` is `!Send`.
        unsafe {
            check_cuda("cuCtxPushCurrent", (cuda.cu_ctx_push_current)(context))?;
        }
        Ok(Self {
            _not_send_sync: std::marker::PhantomData,
        })
    }
}

impl Drop for CudaContextGuard {
    fn drop(&mut self) {
        let Ok(cuda) = cuda() else {
            return;
        };
        // SAFETY: Matches the successful `cuCtxPushCurrent` in `push_primary`
        // on the same thread (`!Send`).
        unsafe {
            let mut popped = std::ptr::null_mut();
            let pop = (cuda.cu_ctx_pop_current)(&mut popped);
            if pop != CUDA_SUCCESS {
                log::warn!("CudaContextGuard drop: cuCtxPopCurrent failed: {pop}");
            }
        }
    }
}

/// Owned CUDA stream bound to CUDA device 0's retained primary context.
///
/// Created with `CU_STREAM_NON_BLOCKING` via [`CudaStream::new_non_blocking`]
/// so work enqueued on this stream does not synchronize implicitly with the
/// legacy default stream.
///
/// Creation, synchronization, and `Drop` push and pop device 0's process-wide
/// primary context so the stream works safely from any thread without replacing
/// the caller's active CUDA context. Dropping the stream drains in-flight work
/// with `cuStreamSynchronize` before destroying the handle. Declare `CudaStream`
/// fields **before** owned device allocations in structs so queued GPU work
/// completes before those buffers are freed.
pub struct CudaStream {
    stream: CUstream,
    context: CUcontext,
}

// SAFETY: `CUstream` and `CUcontext` are thread-safe CUDA Driver API handles,
// and `self.context` is the process-wide retained primary context for device 0.
// Every method and `Drop` pushes and pops `self.context`, so the stream can be
// used or dropped safely from any thread without replacing the caller's context.
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    /// Create a non-blocking CUDA stream (`CU_STREAM_NON_BLOCKING`) on CUDA
    /// device 0's retained primary context without modifying the calling
    /// thread's active CUDA context.
    pub fn new_non_blocking() -> Result<Self, CudaInteropError> {
        let cuda = cuda()?;
        let context = retain_primary_context(cuda)?;
        let mut stream: CUstream = std::ptr::null_mut();
        // SAFETY: `context` is CUDA device 0's process-wide retained primary
        // context and `CU_STREAM_NON_BLOCKING` is a valid `CUstream_flags`
        // value. Always pop the context even on creation failure.
        unsafe {
            check_cuda("cuCtxPushCurrent", (cuda.cu_ctx_push_current)(context))?;
            let result = (cuda.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING);
            let mut popped = std::ptr::null_mut();
            let restore = (cuda.cu_ctx_pop_current)(&mut popped);
            if let Err(err) = check_cuda("cuStreamCreate", result) {
                let _ = restore;
                return Err(err);
            }
            if let Err(err) = check_cuda("cuCtxPopCurrent", restore) {
                if !stream.is_null() && (cuda.cu_ctx_push_current)(context) == CUDA_SUCCESS {
                    let _ = (cuda.cu_stream_destroy_v2)(stream);
                    let mut popped = std::ptr::null_mut();
                    let _ = (cuda.cu_ctx_pop_current)(&mut popped);
                }
                return Err(err);
            }
        }
        if stream.is_null() {
            return Err(CudaInteropError::NotAvailable(
                "cuStreamCreate returned a null stream handle".into(),
            ));
        }
        Ok(Self { stream, context })
    }

    /// Borrow the raw `CUstream` handle (ABI-compatible with `cudaStream_t`
    /// for ONNX Runtime `with_compute_stream` and TensorRT interop).
    ///
    /// The returned pointer remains valid while `self` is alive; callers must
    /// not destroy it.
    pub fn as_raw(&self) -> *mut c_void {
        self.stream
    }

    /// Block until all work previously enqueued on this stream completes.
    ///
    /// Pushes the stream's owning context for the wait and always restores the
    /// caller's prior context.
    pub fn synchronize(&self) -> Result<(), CudaInteropError> {
        let cuda = cuda()?;
        // SAFETY: `self.context` and `self.stream` are valid handles for the
        // lifetime of `self`. Always pop the context even on synchronization error.
        unsafe {
            check_cuda("cuCtxPushCurrent", (cuda.cu_ctx_push_current)(self.context))?;
            let result = (cuda.cu_stream_synchronize)(self.stream);
            let mut popped = std::ptr::null_mut();
            let restore = (cuda.cu_ctx_pop_current)(&mut popped);
            check_cuda("cuStreamSynchronize", result)?;
            check_cuda("cuCtxPopCurrent", restore)
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let Ok(cuda) = cuda() else {
            return;
        };
        // SAFETY: `self.context` and `self.stream` remain valid until
        // `cuStreamDestroy_v2` runs. Push/pop avoids perturbing the dropping
        // thread's active CUDA context.
        unsafe {
            let push = (cuda.cu_ctx_push_current)(self.context);
            if push != CUDA_SUCCESS {
                log::warn!("CudaStream drop: cuCtxPushCurrent failed: {push}");
                return;
            }
            let sync = (cuda.cu_stream_synchronize)(self.stream);
            if sync != CUDA_SUCCESS {
                log::warn!("CudaStream drop: cuStreamSynchronize failed: {sync}");
            }
            let destroy = (cuda.cu_stream_destroy_v2)(self.stream);
            if destroy != CUDA_SUCCESS {
                log::warn!("CudaStream drop: cuStreamDestroy_v2 failed: {destroy}");
            }
            let mut popped = std::ptr::null_mut();
            let pop = (cuda.cu_ctx_pop_current)(&mut popped);
            if pop != CUDA_SUCCESS {
                log::warn!("CudaStream drop: cuCtxPopCurrent failed: {pop}");
            }
        }
    }
}

/// Synchronize the CUDA context (wait for all GPU work to complete).
pub fn cuda_synchronize() -> Result<(), CudaInteropError> {
    let cuda = cuda()?;
    unsafe {
        check_cuda("cuCtxSynchronize", (cuda.cu_ctx_synchronize)())?;
    }
    Ok(())
}

/// Wait for a producer's stream without replacing the caller's CUDA context.
///
/// # Safety
/// `context` must be a live CUDA context and `stream` must belong to it (null
/// selects its default stream). Both must remain valid until this call returns.
pub unsafe fn cuda_wait_stream(
    context: *mut c_void,
    stream: *mut c_void,
) -> Result<(), CudaInteropError> {
    let cuda = cuda()?;
    // Restore the previous context even when the producer reports an asynchronous error.
    unsafe {
        check_cuda("cuCtxPushCurrent", (cuda.cu_ctx_push_current)(context))?;
        let result = (cuda.cu_stream_synchronize)(stream);
        let mut popped = std::ptr::null_mut();
        let restore = (cuda.cu_ctx_pop_current)(&mut popped);
        check_cuda("cuStreamSynchronize", result)?;
        check_cuda("cuCtxPopCurrent", restore)
    }
}

/// Query (free, total) device memory in bytes for CUDA device 0 via the CUDA driver.
///
/// `free` is the OS-wide free device memory (matches `nvidia-smi`), so
/// on NVIDIA it reflects the COMBINED footprint of the wgpu/Vulkan
/// allocations, the NVDEC decode pool, and the TensorRT engine - the
/// honest budget for sizing the lookahead VRAM pool (a Vulkan-only
/// `VK_EXT_memory_budget` query would miss the CUDA-side allocations).
/// Temporarily pushes CUDA device 0's retained primary context so the query
/// always measures device 0 regardless of any other CUDA context active on
/// the calling thread, then restores the caller's context.
pub fn cuda_mem_get_info() -> Result<(usize, usize), CudaInteropError> {
    let cuda = cuda()?;
    let primary_ctx = retain_primary_context(cuda)?;
    let mut free: usize = 0;
    let mut total: usize = 0;
    // SAFETY: `primary_ctx` is CUDA device 0's live retained primary context.
    // Push/pop preserves any existing context on the calling thread.
    unsafe {
        check_cuda("cuCtxPushCurrent", (cuda.cu_ctx_push_current)(primary_ctx))?;
        let res = (cuda.cu_mem_get_info_v2)(&mut free, &mut total);
        let mut popped = std::ptr::null_mut();
        let pop_res = (cuda.cu_ctx_pop_current)(&mut popped);
        check_cuda("cuMemGetInfo_v2", res)?;
        check_cuda("cuCtxPopCurrent", pop_res)?;
    }
    Ok((free, total))
}

/// Process-wide handle to CUDA device 0's retained primary context.
///
/// Retained at most once per process under a mutex so worker threads, seeks,
/// and repeated sessions never leak `cuDevicePrimaryCtxRetain` refcounts and
/// never require CUDA 11+ `_v2` release symbols.
struct PrimaryCudaContext(CUcontext);

// SAFETY: CUDA primary contexts are thread-safe handles once retained.
unsafe impl Send for PrimaryCudaContext {}
unsafe impl Sync for PrimaryCudaContext {}

static PRIMARY_CUDA_CTX: OnceLock<PrimaryCudaContext> = OnceLock::new();
static PRIMARY_CUDA_INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn retain_primary_context(cuda: &CudaFunctions) -> Result<CUcontext, CudaInteropError> {
    if let Some(ctx) = PRIMARY_CUDA_CTX.get() {
        return Ok(ctx.0);
    }
    let _guard = PRIMARY_CUDA_INIT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ctx) = PRIMARY_CUDA_CTX.get() {
        return Ok(ctx.0);
    }
    // SAFETY: `cuInit`, `cuDeviceGet`, and `cuDevicePrimaryCtxRetain` are valid
    // CUDA driver entry points loaded from libcuda. Serializing initialization
    // guarantees a single process-wide retain.
    unsafe {
        check_cuda("cuInit", (cuda.cu_init)(0))?;
        let mut device: CUdevice = 0;
        check_cuda("cuDeviceGet", (cuda.cu_device_get)(&mut device, 0))?;
        let mut primary_ctx: CUcontext = std::ptr::null_mut();
        check_cuda(
            "cuDevicePrimaryCtxRetain",
            (cuda.cu_device_primary_ctx_retain)(&mut primary_ctx, device),
        )?;
        let _ = PRIMARY_CUDA_CTX.set(PrimaryCudaContext(primary_ctx));
        Ok(primary_ctx)
    }
}

/// Ensure a CUDA context is current on this thread.
///
/// FFmpeg's NVDEC backend pushes/pops its CUDA context around decode calls,
/// which may leave no context current after `avcodec_receive_frame`. This
/// function binds the process-wide retained primary context for device 0 if no
/// context is active. Safe to call repeatedly across threads without leaking
/// primary-context references.
pub fn cuda_ensure_context() -> Result<(), CudaInteropError> {
    let cuda = cuda()?;
    unsafe {
        // cuInit must be called before any other driver API function.
        // It is safe to call multiple times (idempotent).
        check_cuda("cuInit", (cuda.cu_init)(0))?;

        let mut ctx: CUcontext = std::ptr::null_mut();
        check_cuda("cuCtxGetCurrent", (cuda.cu_ctx_get_current)(&mut ctx))?;

        if ctx.is_null() {
            let primary_ctx = retain_primary_context(cuda)?;
            check_cuda("cuCtxSetCurrent", (cuda.cu_ctx_set_current)(primary_ctx))?;
            log::debug!(
                "CUDA primary context set on thread {:?}",
                std::thread::current().name()
            );
        }
    }
    Ok(())
}

fn validate_2d_host_bounds(
    slice_len: usize,
    pitch: usize,
    width_bytes: usize,
    height: usize,
) -> Result<(), CudaInteropError> {
    if height == 0 || width_bytes == 0 {
        return Ok(());
    }
    if pitch < width_bytes {
        return Err(CudaInteropError::InvalidArgument(format!(
            "2D host pitch ({pitch}) smaller than row width ({width_bytes})"
        )));
    }
    let required = (height - 1)
        .checked_mul(pitch)
        .and_then(|rows| rows.checked_add(width_bytes))
        .ok_or_else(|| CudaInteropError::InvalidArgument("2D host span overflow".into()))?;
    if slice_len < required {
        return Err(CudaInteropError::InvalidArgument(format!(
            "2D host buffer too small: {slice_len} < {required}"
        )));
    }
    Ok(())
}

/// Copy a 2D region from host memory (CPU) to a CUDA device pointer.
///
/// Used by detector CPU-upload fallbacks (live camera → TrtGpuDetector)
/// where the source buffer lives in system memory but the detector
/// needs a CUDA device pointer. Cost is the PCIe/bus transfer time —
/// about 1-2 ms for a 1080p NV12 Y+UV plane on Jetson.
///
/// # Safety
/// When `height > 0` and `width_bytes > 0`, `dst` must point to a valid,
/// writable CUDA device allocation covering at least
/// `(height - 1) * dst_pitch + width_bytes` bytes with `dst_pitch >= width_bytes`
/// for the active CUDA context.
pub unsafe fn cuda_memcpy_htod_2d(
    dst: CUdeviceptr,
    dst_pitch: usize,
    src: &[u8],
    src_pitch: usize,
    width_bytes: usize,
    height: usize,
) -> Result<(), CudaInteropError> {
    validate_2d_host_bounds(src.len(), src_pitch, width_bytes, height)?;
    if height == 0 || width_bytes == 0 {
        return Ok(());
    }
    let cuda = cuda()?;

    let desc = CudaMemcpy2D {
        src_x_in_bytes: 0,
        src_y: 0,
        src_memory_type: CU_MEMORYTYPE_HOST,
        src_host: src.as_ptr().cast(),
        src_device: 0,
        src_array: std::ptr::null(),
        src_pitch,
        dst_x_in_bytes: 0,
        dst_y: 0,
        dst_memory_type: CU_MEMORYTYPE_DEVICE,
        dst_host: std::ptr::null_mut(),
        dst_device: dst,
        dst_array: std::ptr::null(),
        dst_pitch,
        width_in_bytes: width_bytes,
        height,
    };

    unsafe {
        check_cuda("cuMemcpy2D_v2 (H2D)", (cuda.cu_memcpy_2d_v2)(&desc))?;
    }
    Ok(())
}

/// Asynchronously copy a 2D region from host memory (CPU) to a CUDA device
/// pointer on `stream`.
///
/// Enqueues `cuMemcpy2DAsync_v2` on `stream`'s owning context without using
/// the legacy default stream.
///
/// # Safety
/// When `height > 0` and `width_bytes > 0`:
/// - `dst` must point to a valid, writable CUDA device allocation belonging to
///   `stream`'s context covering at least
///   `(height - 1) * dst_pitch + width_bytes` bytes with
///   `dst_pitch >= width_bytes`.
/// - The caller must keep `src` alive and unmodified (and `dst` alive) until
///   [`CudaStream::synchronize`] completes on `stream`.
pub unsafe fn cuda_memcpy_htod_2d_async(
    dst: CUdeviceptr,
    dst_pitch: usize,
    src: &[u8],
    src_pitch: usize,
    width_bytes: usize,
    height: usize,
    stream: &CudaStream,
) -> Result<(), CudaInteropError> {
    validate_2d_host_bounds(src.len(), src_pitch, width_bytes, height)?;
    if height == 0 || width_bytes == 0 {
        return Ok(());
    }
    let cuda = cuda()?;

    let desc = CudaMemcpy2D {
        src_x_in_bytes: 0,
        src_y: 0,
        src_memory_type: CU_MEMORYTYPE_HOST,
        src_host: src.as_ptr().cast(),
        src_device: 0,
        src_array: std::ptr::null(),
        src_pitch,
        dst_x_in_bytes: 0,
        dst_y: 0,
        dst_memory_type: CU_MEMORYTYPE_DEVICE,
        dst_host: std::ptr::null_mut(),
        dst_device: dst,
        dst_array: std::ptr::null(),
        dst_pitch,
        width_in_bytes: width_bytes,
        height,
    };

    // SAFETY: `stream.context` and `stream.stream` are live handles owned by
    // `stream`, host bounds were validated above, and the caller upholds the
    // `src`/`dst` lifetime contract until `stream.synchronize()` completes.
    unsafe {
        check_cuda(
            "cuCtxPushCurrent",
            (cuda.cu_ctx_push_current)(stream.context),
        )?;
        let result = (cuda.cu_memcpy_2d_async_v2)(&desc, stream.stream);
        let mut popped = std::ptr::null_mut();
        let restore = (cuda.cu_ctx_pop_current)(&mut popped);
        check_cuda("cuMemcpy2DAsync_v2 (H2D)", result)?;
        check_cuda("cuCtxPopCurrent", restore)
    }
}

/// Copy a 2D region between CUDA device pointers (GPU-to-GPU, no CPU involved).
///
/// This replaces the CPU round-trip (`av_hwframe_transfer_data` → swscale → upload).
/// For NV12→NV12 copy, this is a simple device memcpy on the GPU.
pub fn cuda_2d_copy(
    dst: CUdeviceptr,
    dst_pitch: usize,
    src: CUdeviceptr,
    src_pitch: usize,
    width_bytes: usize,
    height: usize,
) -> Result<(), CudaInteropError> {
    let cuda = cuda()?;

    let desc = CudaMemcpy2D {
        src_x_in_bytes: 0,
        src_y: 0,
        src_memory_type: CU_MEMORYTYPE_DEVICE,
        src_host: std::ptr::null(),
        src_device: src,
        src_array: std::ptr::null(),
        src_pitch,
        dst_x_in_bytes: 0,
        dst_y: 0,
        dst_memory_type: CU_MEMORYTYPE_DEVICE,
        dst_host: std::ptr::null_mut(),
        dst_device: dst,
        dst_array: std::ptr::null(),
        dst_pitch,
        width_in_bytes: width_bytes,
        height,
    };

    unsafe {
        check_cuda("cuMemcpy2D_v2", (cuda.cu_memcpy_2d_v2)(&desc))?;
    }

    Ok(())
}

// ── Device memory management ────────────────────────────────────────

/// Allocate `size` bytes of device memory.
///
/// Returns a CUDA device pointer. The caller must free it with
/// [`cuda_mem_free`] when done.
pub fn cuda_mem_alloc(size: usize) -> Result<CUdeviceptr, CudaInteropError> {
    let cuda = cuda()?;
    let mut ptr: CUdeviceptr = 0;
    unsafe {
        check_cuda("cuMemAlloc_v2", (cuda.cu_mem_alloc_v2)(&mut ptr, size))?;
    }
    Ok(ptr)
}

/// Free device memory previously allocated with [`cuda_mem_alloc`].
pub fn cuda_mem_free(ptr: CUdeviceptr) -> Result<(), CudaInteropError> {
    let cuda = cuda()?;
    unsafe {
        check_cuda("cuMemFree_v2", (cuda.cu_mem_free_v2)(ptr))?;
    }
    Ok(())
}

/// Copy `size` bytes from device memory to host memory.
///
/// # Safety
/// `dst` must point to at least `size` bytes of valid host memory.
pub unsafe fn cuda_memcpy_dtoh(
    dst: *mut c_void,
    src: CUdeviceptr,
    size: usize,
) -> Result<(), CudaInteropError> {
    let cuda = cuda()?;
    unsafe {
        check_cuda("cuMemcpyDtoH_v2", (cuda.cu_memcpy_dtoh_v2)(dst, src, size))?;
    }
    Ok(())
}

/// Copy a 2D region from device memory to host memory.
///
/// Like [`cuda_2d_copy`] but the destination is host memory.
///
/// # Safety
/// When `height > 0` and `width_bytes > 0`, `src` must point to a valid,
/// readable CUDA device allocation covering at least
/// `(height - 1) * src_pitch + width_bytes` bytes with `src_pitch >= width_bytes`
/// for the active CUDA context.
pub unsafe fn cuda_2d_copy_dtoh(
    dst: &mut [u8],
    dst_pitch: usize,
    src: CUdeviceptr,
    src_pitch: usize,
    width_bytes: usize,
    height: usize,
) -> Result<(), CudaInteropError> {
    validate_2d_host_bounds(dst.len(), dst_pitch, width_bytes, height)?;
    if height == 0 || width_bytes == 0 {
        return Ok(());
    }
    let cuda = cuda()?;

    let desc = CudaMemcpy2D {
        src_x_in_bytes: 0,
        src_y: 0,
        src_memory_type: CU_MEMORYTYPE_DEVICE,
        src_host: std::ptr::null(),
        src_device: src,
        src_array: std::ptr::null(),
        src_pitch,
        dst_x_in_bytes: 0,
        dst_y: 0,
        dst_memory_type: CU_MEMORYTYPE_HOST,
        dst_host: dst.as_mut_ptr().cast(),
        dst_device: 0,
        dst_array: std::ptr::null(),
        dst_pitch,
        width_in_bytes: width_bytes,
        height,
    };

    unsafe {
        check_cuda("cuMemcpy2D_v2", (cuda.cu_memcpy_2d_v2)(&desc))?;
    }

    Ok(())
}

/// Fill `count` bytes of device memory with `value`.
pub fn cuda_memset_d8(ptr: CUdeviceptr, value: u8, count: usize) -> Result<(), CudaInteropError> {
    let cuda = cuda()?;
    unsafe {
        check_cuda("cuMemsetD8_v2", (cuda.cu_memset_d8_v2)(ptr, value, count))?;
    }
    Ok(())
}

// ── CUDA kernel management ─────────────────────────────────────────

/// A loaded CUDA kernel (module + function), ready for launch.
///
/// Created from PTX source via [`CudaKernel::from_ptx`]. The module
/// is unloaded on its owning context when the kernel is dropped.
pub struct CudaKernel {
    module: CUmodule,
    function: CUfunction,
    context: CUcontext,
}

// SAFETY: `CudaKernel` holds opaque CUDA module, function, and context handles.
// Launch and drop push/pop `self.context`, so the kernel can be shared and
// dropped safely across threads.
unsafe impl Send for CudaKernel {}
unsafe impl Sync for CudaKernel {}

impl CudaKernel {
    /// Load a kernel from PTX source on CUDA device 0's retained primary
    /// context without modifying the calling thread's active CUDA context.
    ///
    /// `ptx` must be a null-terminated PTX string. `func_name` is the
    /// `extern "C" __global__` entry point name.
    pub fn from_ptx(ptx: &[u8], func_name: &str) -> Result<Self, CudaInteropError> {
        let ptx_cstr = std::ffi::CStr::from_bytes_with_nul(ptx).map_err(|_| {
            CudaInteropError::InvalidArgument(
                "PTX source must be a null-terminated string without interior NUL bytes".into(),
            )
        })?;
        let c_name = std::ffi::CString::new(func_name)
            .map_err(|_| CudaInteropError::InvalidArgument("invalid kernel name".into()))?;
        let cuda = cuda()?;
        let context = retain_primary_context(cuda)?;
        let mut module: CUmodule = std::ptr::null_mut();
        let mut function: CUfunction = std::ptr::null_mut();

        // SAFETY: `context` is CUDA device 0's process-wide retained primary
        // context, and `ptx_cstr` / `c_name` are valid NUL-terminated C strings.
        // Always pop the context and unload `module` on partial failure.
        unsafe {
            check_cuda("cuCtxPushCurrent", (cuda.cu_ctx_push_current)(context))?;
            let load_res = check_cuda(
                "cuModuleLoadData",
                (cuda.cu_module_load_data)(&mut module, ptx_cstr.as_ptr().cast()),
            );
            let func_res = match load_res {
                Ok(()) => {
                    let res = check_cuda(
                        "cuModuleGetFunction",
                        (cuda.cu_module_get_function)(&mut function, module, c_name.as_ptr()),
                    );
                    if res.is_err() {
                        let _ = (cuda.cu_module_unload)(module);
                    }
                    res
                }
                Err(err) => Err(err),
            };
            let mut popped = std::ptr::null_mut();
            let restore = (cuda.cu_ctx_pop_current)(&mut popped);
            func_res?;
            if let Err(err) = check_cuda("cuCtxPopCurrent", restore) {
                if (cuda.cu_ctx_push_current)(context) == CUDA_SUCCESS {
                    let _ = (cuda.cu_module_unload)(module);
                    let mut popped = std::ptr::null_mut();
                    let _ = (cuda.cu_ctx_pop_current)(&mut popped);
                }
                return Err(err);
            }
        }

        log::debug!("CUDA kernel '{func_name}' loaded from PTX");
        Ok(Self {
            module,
            function,
            context,
        })
    }

    /// Launch the kernel on `stream` with the given grid/block dimensions and arguments.
    ///
    /// Returns [`CudaInteropError::InvalidArgument`] if `stream` belongs to a
    /// different CUDA context than this kernel's module.
    ///
    /// # Safety
    /// `args` must be an array of pointers to the kernel arguments,
    /// matching the kernel's parameter list in order and type. Any device
    /// memory referenced by `args` must belong to `stream`'s context and remain
    /// valid until [`CudaStream::synchronize`] completes on `stream`.
    pub unsafe fn launch_on_stream(
        &self,
        stream: &CudaStream,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), CudaInteropError> {
        if self.context != stream.context {
            return Err(CudaInteropError::InvalidArgument(
                "CUDA kernel and stream belong to different contexts".into(),
            ));
        }
        let cuda = cuda()?;
        // SAFETY: `self.context` matches `stream.context`, `self.function` and
        // `stream.stream` are live handles in that context, and the caller
        // upholds the kernel argument ABI contract. Always pop the context.
        unsafe {
            check_cuda("cuCtxPushCurrent", (cuda.cu_ctx_push_current)(self.context))?;
            let result = (cuda.cu_launch_kernel)(
                self.function,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem,
                stream.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            let mut popped = std::ptr::null_mut();
            let restore = (cuda.cu_ctx_pop_current)(&mut popped);
            check_cuda("cuLaunchKernel", result)?;
            check_cuda("cuCtxPopCurrent", restore)
        }
    }
}

impl Drop for CudaKernel {
    fn drop(&mut self) {
        let Ok(cuda) = cuda() else {
            return;
        };
        // SAFETY: `self.context` and `self.module` are valid handles until
        // `cuModuleUnload` runs. Push/pop avoids perturbing the dropping
        // thread's active CUDA context.
        unsafe {
            let push = (cuda.cu_ctx_push_current)(self.context);
            if push != CUDA_SUCCESS {
                log::warn!("CudaKernel drop: cuCtxPushCurrent failed: {push}");
                return;
            }
            let unload = (cuda.cu_module_unload)(self.module);
            if unload != CUDA_SUCCESS {
                log::warn!("CudaKernel drop: cuModuleUnload failed: {unload}");
            }
            let mut popped = std::ptr::null_mut();
            let pop = (cuda.cu_ctx_pop_current)(&mut popped);
            if pop != CUDA_SUCCESS {
                log::warn!("CudaKernel drop: cuCtxPopCurrent failed: {pop}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_available() {
        // This test is informational — it passes on both CUDA and non-CUDA systems.
        if is_cuda_available() {
            println!("CUDA is available");
            let uuid = get_cuda_device_uuid().expect("should get UUID");
            println!(
                "CUDA device UUID: {}",
                uuid.iter().map(|b| format!("{b:02x}")).collect::<String>()
            );
        } else {
            println!("CUDA not available (expected on non-NVIDIA systems)");
        }
    }

    #[test]
    fn host_2d_copy_and_ptx_reject_invalid_arguments_before_driver_call() {
        let one = [0u8; 1];
        // SAFETY: invalid host bounds or zero-sized copies return before invoking CUDA.
        unsafe {
            assert!(matches!(
                cuda_memcpy_htod_2d(0, 16, &one, 16, 16, 2),
                Err(CudaInteropError::InvalidArgument(_))
            ));
            assert!(matches!(
                cuda_memcpy_htod_2d(0, 16, &[0u8; 32], 8, 16, 2),
                Err(CudaInteropError::InvalidArgument(_))
            ));
            assert!(matches!(
                cuda_memcpy_htod_2d(0, 16, &[0u8; 32], usize::MAX, 16, 3),
                Err(CudaInteropError::InvalidArgument(_))
            ));
            assert!(cuda_memcpy_htod_2d(0, 16, &[], 0, 0, 2).is_ok());

            let mut dst = [0u8; 1];
            assert!(matches!(
                cuda_2d_copy_dtoh(&mut dst, 16, 0, 16, 16, 2),
                Err(CudaInteropError::InvalidArgument(_))
            ));
            assert!(matches!(
                cuda_2d_copy_dtoh(&mut [0u8; 32], 8, 0, 16, 16, 2),
                Err(CudaInteropError::InvalidArgument(_))
            ));
            assert!(cuda_2d_copy_dtoh(&mut [], 0, 0, 0, 16, 0).is_ok());
        }

        assert!(matches!(
            CudaKernel::from_ptx(b"", "k"),
            Err(CudaInteropError::InvalidArgument(_))
        ));
        assert!(matches!(
            CudaKernel::from_ptx(b".version 7.0", "k"),
            Err(CudaInteropError::InvalidArgument(_))
        ));
        assert!(matches!(
            CudaKernel::from_ptx(b".version 7.0\0extra\0", "k"),
            Err(CudaInteropError::InvalidArgument(_))
        ));
        assert!(matches!(
            CudaKernel::from_ptx(b".version 7.0\0", "bad\0name"),
            Err(CudaInteropError::InvalidArgument(_))
        ));
    }

    #[test]
    fn non_blocking_stream_async_2d_copy_and_ptx_kernel_roundtrip() {
        if !is_cuda_available() {
            return;
        }

        struct DeviceBuf(CUdeviceptr);
        impl DeviceBuf {
            fn alloc(bytes: usize) -> Self {
                Self(cuda_mem_alloc(bytes).expect("cuMemAlloc_v2"))
            }
        }
        impl Drop for DeviceBuf {
            fn drop(&mut self) {
                let _ = cuda_mem_free(self.0);
            }
        }

        const ADD_ONE_PTX: &[u8] = b"
.version 7.0
.target sm_50
.address_size 64

.visible .entry add_one_bytes(
    .param .u64 ptr,
    .param .u32 count
)
{
    .reg .u32 %idx, %n;
    .reg .u64 %base, %addr;
    .reg .u16 %val;
    .reg .pred %p;

    mov.u32 %idx, %tid.x;
    ld.param.u32 %n, [count];
    setp.ge.u32 %p, %idx, %n;
    @%p bra done;

    ld.param.u64 %base, [ptr];
    cvt.u64.u32 %addr, %idx;
    add.u64 %addr, %base, %addr;
    ld.global.u8 %val, [%addr];
    add.u16 %val, %val, 1;
    st.global.u8 [%addr], %val;

done:
    ret;
}
\0";

        // Create stream and kernel on a thread with no prior context binding,
        // skipping cleanly if the driver loads without any visible CUDA device.
        let stream = match CudaStream::new_non_blocking() {
            Ok(stream) => stream,
            Err(CudaInteropError::CudaError {
                function: "cuInit" | "cuDeviceGet",
                ..
            }) => return,
            Err(err) => panic!("create non-blocking CUDA stream: {err}"),
        };
        assert!(!stream.as_raw().is_null());
        stream.synchronize().expect("empty stream synchronize");
        let kernel = CudaKernel::from_ptx(ADD_ONE_PTX, "add_one_bytes").expect("load PTX kernel");

        // Validate async 2D copy argument checking and empty-copy no-op.
        // SAFETY: invalid host bounds and empty copies return before dereferencing dst.
        unsafe {
            assert!(matches!(
                cuda_memcpy_htod_2d_async(0, 16, &[0u8; 1], 16, 16, 2, &stream),
                Err(CudaInteropError::InvalidArgument(_))
            ));
            assert!(cuda_memcpy_htod_2d_async(0, 16, &[], 0, 0, 2, &stream).is_ok());
        }

        // Tiny allocation (64 bytes): 4 rows x 8 bytes copied from a pitched host buffer (pitch 12)
        // into a pitched device buffer (pitch 16), then incremented in place by a PTX kernel.
        const WIDTH: usize = 8;
        const HEIGHT: usize = 4;
        const SRC_PITCH: usize = 12;
        const DST_PITCH: usize = 16;

        let _ctx = CudaContextGuard::push_primary().expect("push primary CUDA context");
        let buf = DeviceBuf::alloc(DST_PITCH * HEIGHT);
        let mut host_src = vec![0xAAu8; SRC_PITCH * HEIGHT];
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                host_src[row * SRC_PITCH + col] = (row * 16 + col) as u8;
            }
        }
        // Drop `stream` first (draining async work) before `host_src`, `buf`, and `_ctx`.
        let stream = stream;

        // SAFETY: `buf` covers `DST_PITCH * HEIGHT` bytes in `stream`'s context and
        // `host_src` remains live until `stream.synchronize()` completes below.
        unsafe {
            cuda_memcpy_htod_2d_async(
                buf.0, DST_PITCH, &host_src, SRC_PITCH, WIDTH, HEIGHT, &stream,
            )
            .expect("cuda_memcpy_htod_2d_async");
        }
        stream.synchronize().expect("sync after async H2D");

        let mut after_copy = vec![0u8; WIDTH * HEIGHT];
        // SAFETY: `after_copy` has `WIDTH * HEIGHT` bytes matching `buf`'s 2D copy region.
        unsafe {
            cuda_2d_copy_dtoh(&mut after_copy, WIDTH, buf.0, DST_PITCH, WIDTH, HEIGHT)
                .expect("D2H verify copy");
        }
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                assert_eq!(after_copy[row * WIDTH + col], (row * 16 + col) as u8);
            }
        }

        // Launch PTX kernel on the non-blocking stream over the entire 64-byte device buffer.
        let mut ptr_arg = buf.0;
        let mut count_arg = (DST_PITCH * HEIGHT) as u32;
        let mut args: [*mut c_void; 2] = [
            (&mut ptr_arg as *mut u64).cast(),
            (&mut count_arg as *mut u32).cast(),
        ];
        // SAFETY: `args` matches `add_one_bytes(u64 ptr, u32 count)` and `buf` covers `count_arg` bytes.
        unsafe {
            kernel
                .launch_on_stream(&stream, (1, 1, 1), (64, 1, 1), 0, &mut args)
                .expect("launch_on_stream");
        }
        stream.synchronize().expect("sync after kernel launch");

        let mut after_kernel = vec![0u8; WIDTH * HEIGHT];
        // SAFETY: `after_kernel` matches the 2D region in `buf`, and `stream` has drained.
        unsafe {
            cuda_2d_copy_dtoh(&mut after_kernel, WIDTH, buf.0, DST_PITCH, WIDTH, HEIGHT)
                .expect("D2H verify kernel");
        }
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                assert_eq!(
                    after_kernel[row * WIDTH + col],
                    ((row * 16 + col) as u8).wrapping_add(1)
                );
            }
        }
    }
}
