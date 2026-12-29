//! Metal compute pipeline for GPU-side image preprocessing.
//!
//! Provides a fused NV12-to-CHW-tensor compute shader that reads
//! VideoToolbox-decoded NV12 planes (via `CVMetalTextureCache`) and
//! outputs a float32 CHW tensor ready for YOLO inference.
//!
//! The shader performs in a single dispatch:
//! 1. NV12 (Y + UV planes) to RGB color conversion (BT.709)
//! 2. Bilinear resize to model input dimensions
//! 3. Letterbox padding with grey (114/255)
//! 4. Normalize to \[0,1\] and transpose HWC to CHW
//!
//! The output `MTLBuffer` uses shared storage mode (Apple Silicon
//! unified memory), so the CPU can read the tensor data directly
//! without an explicit GPU-to-CPU copy.

use metal::{Buffer, CommandQueue, ComputePipelineState, Device, MTLResourceOptions, MTLSize};

use reco_core::gpu::GpuContext;
use reco_interop::metal::{CVPixelBufferRef, MetalInteropError, MetalTextureCache};

/// Errors from Metal compute operations.
#[derive(Debug, thiserror::Error)]
pub(crate) enum MetalComputeError {
    /// Metal interop error (texture cache, device access).
    #[error("Metal interop: {0}")]
    Interop(#[from] MetalInteropError),

    /// MSL shader compilation failed.
    #[error("MSL compile error: {0}")]
    ShaderCompile(String),

    /// Failed to create a Metal resource.
    #[error("Metal resource creation failed: {0}")]
    ResourceCreation(String),

    /// Compute dispatch or execution failed.
    #[error("Metal compute error: {0}")]
    Compute(String),
}

mod params;
use params::PreprocessParams;
#[cfg(test)]
mod tests;

/// MSL source for the fused NV12-to-CHW preprocessing kernel.
///
/// This compute shader reads Y (R8Unorm) and UV (RG8Unorm) textures
/// from `CVMetalTextureCache` and outputs a float32 CHW tensor suitable
/// for YOLO inference. It performs NV12-to-RGB conversion (BT.709),
/// bilinear resize, letterbox padding, and HWC-to-CHW normalization
/// in a single GPU dispatch.
const PREPROCESS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct PreprocessParams {
    uint src_w;
    uint src_h;
    uint dst_size;
    uint _pad;
    float scale;
    uint pad_x;
    uint pad_y;
    uint new_w;
    uint new_h;
    uint is_full_range;
    uint _pad2[2];
};

kernel void nv12_to_chw_tensor(
    texture2d<float, access::sample> y_tex   [[texture(0)]],
    texture2d<float, access::sample> uv_tex  [[texture(1)]],
    device float* output                      [[buffer(0)]],
    constant PreprocessParams& params         [[buffer(1)]],
    uint2 gid                                 [[thread_position_in_grid]])
{
    uint sz = params.dst_size;
    if (gid.x >= sz || gid.y >= sz) return;

    uint plane_size = sz * sz;
    uint idx = gid.y * sz + gid.x;

    // Check if this pixel is in the letterbox padding region.
    float fx = float(gid.x) - params.pad_x;
    float fy = float(gid.y) - params.pad_y;

    if (fx < 0.0 || fy < 0.0 || fx >= params.new_w || fy >= params.new_h) {
        // Grey fill (114/255 = 0.447)
        float grey = 0.44705882;
        output[idx]                  = grey;
        output[plane_size + idx]     = grey;
        output[2 * plane_size + idx] = grey;
        return;
    }

    // Map back to source coordinates using pixel-center bilinear sampling.
    float src_x = (fx + 0.5) / params.scale - 0.5;
    float src_y = (fy + 0.5) / params.scale - 0.5;

    // Normalized texture coordinates for Metal sampler.
    float2 tex_coord = float2(
        (src_x + 0.5) / float(params.src_w),
        (src_y + 0.5) / float(params.src_h)
    );

    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);

    // Sample Y and UV planes.
    float y_val = y_tex.sample(s, tex_coord).r;
    float2 uv_val = uv_tex.sample(s, tex_coord).rg;

    // YUV to RGB conversion.
    float y, cb, cr;
    if (params.is_full_range != 0) {
        // Full range (420f): Y [0,255], UV [0,255]
        y  = y_val;
        cb = uv_val.x - 0.5;
        cr = uv_val.y - 0.5;
    } else {
        // Video range (420v): Y [16,235], UV [16,240]
        y  = (y_val - 0.0627451) * 1.164384;  // (Y - 16/255) * 255/219
        cb = (uv_val.x - 0.5) * 1.138393;     // (U - 128/255) * 255/224
        cr = (uv_val.y - 0.5) * 1.138393;     // (V - 128/255) * 255/224
    }

    // BT.709 YCbCr -> RGB (matches fisheye.wgsl)
    float r = y + 1.5748 * cr;
    float g = y - 0.1873 * cb - 0.4681 * cr;
    float b = y + 1.8556 * cb;

    // Clamp to [0,1] (already normalized since Metal textures are [0,1]).
    r = clamp(r, 0.0f, 1.0f);
    g = clamp(g, 0.0f, 1.0f);
    b = clamp(b, 0.0f, 1.0f);

    // Write as CHW (channel-first, planar layout).
    output[idx]                  = r;
    output[plane_size + idx]     = g;
    output[2 * plane_size + idx] = b;
}
"#;

/// Metal compute pipeline for NV12-to-CHW tensor preprocessing.
///
/// Pre-allocates the compute pipeline state and output buffer.
/// Reuse across cameras; only the model input dimension fixes the output allocation.
pub(crate) struct MetalPreprocessPipeline {
    queue: CommandQueue,
    pipeline_state: ComputePipelineState,
    texture_cache: MetalTextureCache,
    output_buffer: Buffer,
    params_buffer: Buffer,
    input_size: u32,
}

// SAFETY: Metal device, queue, buffers, and pipeline state are thread-safe.
// The texture cache is also Send+Sync (CVMetalTextureCacheRef is thread-safe per Apple docs).
// We only use this from the session's render thread.
unsafe impl Send for MetalPreprocessPipeline {}

impl MetalPreprocessPipeline {
    /// Create a new preprocessing pipeline.
    ///
    /// `input_size` is the YOLO model's square input dimension (e.g. 1280).
    /// `gpu` provides the Metal device via wgpu's HAL.
    pub(crate) fn new(gpu: &GpuContext, input_size: u32) -> Result<Self, MetalComputeError> {
        objc2::rc::autoreleasepool(|_| Self::new_inner(gpu, input_size))
    }

    fn new_inner(gpu: &GpuContext, input_size: u32) -> Result<Self, MetalComputeError> {
        use reco_core::wgpu::hal::api::Metal;

        // Extract the raw MTLDevice from wgpu. wgpu-hal 28's metal
        // backend exposes raw_device() as &metal::Device; we clone it
        // (sends Objective-C `retain`) to get an owned Device.
        let device: Device = unsafe {
            let hal_device = gpu
                .device()
                .as_hal::<Metal>()
                .ok_or(MetalInteropError::NotMetal)?;
            hal_device.raw_device().to_owned()
        };

        // Compile MSL source at runtime. metal crate 0.33 takes &str
        // directly (no NSString wrapping needed) and returns a
        // Result<Library, String>.
        let options = metal::CompileOptions::new();
        let library = device
            .new_library_with_source(PREPROCESS_MSL, &options)
            .map_err(MetalComputeError::ShaderCompile)?;

        let function = library
            .get_function("nv12_to_chw_tensor", None)
            .map_err(|_| MetalComputeError::ShaderCompile("kernel function not found".into()))?;

        let pipeline_state = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| MetalComputeError::ResourceCreation(format!("pipeline: {e}")))?;

        // Create command queue for compute dispatches. In metal crate
        // 0.33, new_command_queue() returns CommandQueue directly.
        let queue = device.new_command_queue();

        // Create texture cache for importing CVPixelBuffer planes.
        let texture_cache = MetalTextureCache::new(gpu)?;

        // Allocate output buffer: 3 * input_size * input_size * sizeof(f32).
        let tensor_bytes = input_size
            .checked_mul(input_size)
            .and_then(|pixels| pixels.checked_mul(3))
            .and_then(|elements| (elements as usize).checked_mul(4))
            .filter(|&bytes| bytes > 0 && bytes as u64 <= device.max_buffer_length())
            .ok_or_else(|| {
                MetalComputeError::ResourceCreation("invalid model tensor size".into())
            })?;
        let output_buffer =
            device.new_buffer(tensor_bytes as u64, MTLResourceOptions::StorageModeShared);

        // Allocate params buffer.
        let params_bytes = std::mem::size_of::<PreprocessParams>();
        let params_buffer =
            device.new_buffer(params_bytes as u64, MTLResourceOptions::StorageModeShared);

        log::info!(
            "MetalPreprocessPipeline ready: model={}x{}, buffer={:.1}MB",
            input_size,
            input_size,
            tensor_bytes as f64 / 1024.0 / 1024.0,
        );

        Ok(Self {
            queue,
            pipeline_state,
            texture_cache,
            output_buffer,
            params_buffer,
            input_size,
        })
    }

    /// Run the preprocessing pipeline on a CVPixelBuffer.
    ///
    /// Returns a reference to the output tensor data as `&[f32]` in CHW layout
    /// (`[3, input_size, input_size]`). The slice is valid until the next call
    /// to `preprocess` (it points into the shared MTLBuffer).
    ///
    /// # Safety
    ///
    /// `cv_pixel_buffer` must be a valid, non-null `CVPixelBufferRef`.
    pub(crate) unsafe fn preprocess(
        &mut self,
        cv_pixel_buffer: CVPixelBufferRef,
        size: (u32, u32),
        gpu: &GpuContext,
    ) -> Result<&mut [f32], MetalComputeError> {
        use reco_core::wgpu::hal::api::Metal;

        reco_core::profile_scope!("metal_preprocess");

        if cv_pixel_buffer.is_null() {
            return Err(MetalInteropError::InvalidLayout.into());
        }

        // Drain autoreleased MTLCommandBuffer / MTLComputeCommandEncoder objects
        // created on this thread after each synchronous compute dispatch.
        let dispatch_result = objc2::rc::autoreleasepool(|_| -> Result<(), MetalComputeError> {
            let format = unsafe { reco_interop::metal::pixel_buffer_format(cv_pixel_buffer) };
            let full_range = format == 0x34323066 || format == 0x78663230;
            let params = PreprocessParams::new(size, self.input_size, full_range)
                .map_err(|e| MetalComputeError::Compute(e.to_string()))?;
            let (y_plane, uv_plane) =
                unsafe { self.texture_cache.import_nv12(cv_pixel_buffer, gpu)? };
            if (y_plane.texture.width(), y_plane.texture.height()) != size {
                return Err(MetalInteropError::InvalidLayout.into());
            }

            unsafe {
                let params_ptr = self.params_buffer.contents() as *mut PreprocessParams;
                params_ptr.write(params);
            }

            // Create command buffer and compute encoder. In metal crate
            // 0.33, these return borrowed references (CommandBufferRef /
            // ComputeCommandEncoderRef) directly, no Option.
            let cmd_buf = self.queue.new_command_buffer();
            let encoder = cmd_buf.new_compute_command_encoder();

            encoder.set_compute_pipeline_state(&self.pipeline_state);

            // Extract raw MTLTexture references from wgpu textures one at a time
            // so we never hold two wgpu snatch-lock guards simultaneously.
            // `y_plane` and `uv_plane` stay alive until after `wait_until_completed`.
            {
                let y_hal = unsafe {
                    y_plane
                        .texture
                        .as_hal::<Metal>()
                        .ok_or(MetalInteropError::NotMetal)?
                };
                encoder.set_texture(0, Some(unsafe { y_hal.raw_handle() }));
            }
            {
                let uv_hal = unsafe {
                    uv_plane
                        .texture
                        .as_hal::<Metal>()
                        .ok_or(MetalInteropError::NotMetal)?
                };
                encoder.set_texture(1, Some(unsafe { uv_hal.raw_handle() }));
            }

            // metal crate's set_buffer takes (index, Option<&BufferRef>, offset).
            encoder.set_buffer(0, Some(&self.output_buffer), 0);
            encoder.set_buffer(1, Some(&self.params_buffer), 0);

            // Dispatch threadgroups.
            let sz = self.input_size as usize;
            let threadgroups = MTLSize {
                width: sz.div_ceil(16) as u64,
                height: sz.div_ceil(16) as u64,
                depth: 1,
            };
            let threads_per_group = MTLSize {
                width: 16,
                height: 16,
                depth: 1,
            };
            encoder.dispatch_thread_groups(threadgroups, threads_per_group);
            encoder.end_encoding();

            // Submit and wait for completion.
            cmd_buf.commit();
            cmd_buf.wait_until_completed();
            if cmd_buf.status() != metal::MTLCommandBufferStatus::Completed {
                return Err(MetalComputeError::Compute(format!(
                    "preprocessing command ended with {:?}",
                    cmd_buf.status()
                )));
            }
            Ok(())
        });

        // Evict completed CVMetalTexture wrappers immediately (even on error)
        // after `y_plane`, `uv_plane`, and `cmd_buf` have been released.
        self.texture_cache.flush();
        dispatch_result?;

        // SAFETY: The output MTLBuffer has StorageModeShared (unified memory).
        // We have exclusive access after wait_until_completed(). Returning &mut
        // is correct since the caller needs mutation for CoreML's MLMultiArray.
        let sz = self.input_size as usize;
        let float_count = 3 * sz * sz;
        let result = unsafe {
            std::slice::from_raw_parts_mut(self.output_buffer.contents() as *mut f32, float_count)
        };

        Ok(result)
    }

    /// Flush the texture cache to release stale entries.
    pub(crate) fn flush_cache(&self) {
        self.texture_cache.flush();
    }
}
