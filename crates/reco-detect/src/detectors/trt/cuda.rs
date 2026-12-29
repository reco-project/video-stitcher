//! Owned CUDA allocations and ordered transfers for native TensorRT.

use super::{Result, sys};
use reco_interop::cuda::{CUdeviceptr, CudaContextGuard, CudaStream};
use std::ffi::c_void;

fn check(operation: &str, status: i32) -> Result<()> {
    if status != 0 {
        return Err(format!("{operation} failed: CUDA error {status}").into());
    }
    Ok(())
}

pub(super) fn context_for_drop() -> Option<CudaContextGuard> {
    match CudaContextGuard::push_primary() {
        Ok(guard) => Some(guard),
        Err(error) => {
            log::warn!("TensorRT cleanup: {error}");
            None
        }
    }
}

pub(super) struct CudaBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: Exclusive allocation ownership; all queued work finishes before it is freed.
unsafe impl Send for CudaBuffer {}

impl CudaBuffer {
    pub fn new(bytes: usize) -> Result<Self> {
        let _ctx = CudaContextGuard::push_primary()?;
        let mut ptr = std::ptr::null_mut();
        check("cudaMalloc", unsafe {
            sys::trt_cuda_malloc(&mut ptr, bytes)
        })?;
        Ok(Self { ptr, bytes })
    }

    pub fn ptr(&self) -> CUdeviceptr {
        self.ptr as CUdeviceptr
    }

    pub fn fill(&self, value: u8, stream: &CudaStream) -> Result<()> {
        let _ctx = CudaContextGuard::push_primary()?;
        check("cudaMemsetAsync", unsafe {
            sys::trt_cuda_memset(self.ptr, value as i32, self.bytes, stream.as_raw())
        })
    }

    pub fn copy_from_host_bytes(&self, data: &[u8], stream: &CudaStream) -> Result<()> {
        if data.len() != self.bytes {
            return Err(format!(
                "TensorRT input buffer size mismatch: got {} bytes, expected {}",
                data.len(),
                self.bytes
            )
            .into());
        }
        let _ctx = CudaContextGuard::push_primary()?;
        let result = check("cudaMemcpyAsync H2D", unsafe {
            sys::trt_cuda_memcpy_h2d(self.ptr, data.as_ptr().cast(), self.bytes, stream.as_raw())
        });
        // Synchronize before returning so borrowed pageable host buffers stay valid.
        let completion = stream.synchronize().map_err(Into::into);
        result.and(completion)
    }

    pub fn copy_to_host_bytes(&self, data: &mut [u8], stream: &CudaStream) -> Result<()> {
        if data.len() != self.bytes {
            return Err(format!(
                "TensorRT output buffer size mismatch: got {} bytes, expected {}",
                data.len(),
                self.bytes
            )
            .into());
        }
        let _ctx = CudaContextGuard::push_primary()?;
        let result = check("cudaMemcpyAsync D2H", unsafe {
            sys::trt_cuda_memcpy_d2h(
                data.as_mut_ptr().cast(),
                self.ptr,
                self.bytes,
                stream.as_raw(),
            )
        });
        // The borrowed host storage cannot be released with a transfer in flight.
        let completion = stream.synchronize().map_err(Into::into);
        result.and(completion)
    }

    pub fn copy_to_host(&self, data: &mut [f32], stream: &CudaStream) -> Result<()> {
        self.copy_to_host_bytes(bytemuck::cast_slice_mut(data), stream)
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if let Some(_ctx) = context_for_drop() {
            unsafe { sys::trt_cuda_free(self.ptr) };
        }
    }
}
