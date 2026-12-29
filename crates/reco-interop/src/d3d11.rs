//! D3D11VA to wgpu zero-copy interop via staging textures and shared GPU fences.
//!
//! Copies FFmpeg's D3D11VA decoded NV12/P010 frames to shared staging textures,
//! then imports those into wgpu via DX12 shared handles. Eliminates the
//! GPU -> CPU -> GPU roundtrip.
//!
//! ## Architecture
//!
//! ```text
//! D3D11VA decode pool (FFmpeg-owned)
//!        |  CopySubresourceRegion + D3D11 fence Signal (GPU-side)
//! D3D11 staging texture (SHARED_NTHANDLE, on FFmpeg's D3D11 device)
//!        |  NT handle -> DX12 OpenSharedHandle + DX12 queue Wait (GPU-side)
//! wgpu NV12/P010 texture -> Plane0 (R8/R16 Y) + Plane1 (Rg8/Rg16 UV)
//!        |
//! stitch render pass + DX12 queue Signal (GPU-side per-slot reuse fence)
//! ```
//!
//! The staging pool is initialized lazily on the first `stage_frames` call
//! (or eagerly via [`D3d11StagingPool::init_with_retained_device`]). It uses
//! FFmpeg's D3D11 device so `CopySubresourceRegion` never crosses device
//! boundaries, which would hang on NVIDIA GPUs. When D3D11.4 shared fences
//! are unavailable, it falls back to a D3D11 event query and per-slot
//! `wgpu::SubmissionIndex` waits.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use thiserror::Error;

use crate::format::GpuPixelFormat;
use crate::gpu::{AdapterLuid, DxgiAdapterEntry, GpuContext, find_dxgi_adapter_index_by_luid};

use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE, S_OK, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_ASYNC_GETDATA_DONOTFLUSH, D3D11_BOX, D3D11_CREATE_DEVICE_SINGLETHREADED,
    D3D11_FENCE_FLAG_SHARED, D3D11_QUERY_DESC, D3D11_QUERY_EVENT, D3D11_RESOURCE_MISC_SHARED,
    D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Device,
    ID3D11Device5, ID3D11DeviceContext, ID3D11DeviceContext4, ID3D11Fence, ID3D11Multithread,
    ID3D11Query, ID3D11Texture2D,
};
use windows::Win32::Graphics::Direct3D12::{ID3D12Fence, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND,
    IDXGIDevice, IDXGIFactory1, IDXGIResource1,
};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, ResetEvent, WaitForSingleObject};
use windows::core::{Interface, PCWSTR};

/// Cap pinned source batches to stay within FFmpeg's fixed D3D11VA decode pool.
const MAX_IN_FLIGHT_COPIES: usize = 2;

/// Bounded wait (ms) when draining pending D3D11 copies on teardown.
const DROP_DRAIN_TIMEOUT_MS: u32 = 5_000;

/// RAII wrapper for a Win32 kernel `HANDLE` (shared NT handle or wait event).
struct OwnedHandle(HANDLE);

// SAFETY: Win32 kernel handles are process-global identifiers that can be waited on
// and closed from any thread once ownership is uniquely held here.
unsafe impl Send for OwnedHandle {}
unsafe impl Sync for OwnedHandle {}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() && !self.0.0.is_null() {
            // SAFETY: `OwnedHandle` exclusively owns this live kernel handle.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

/// Retained COM reference to a D3D11 decode device (`ID3D11Device`).
///
/// Safe callers cannot construct this from an arbitrary pointer; obtaining one
/// requires the `unsafe` [`Self::from_raw`] boundary. Cloning retains another COM
/// reference (`AddRef`) and dropping releases it (`Release`).
#[derive(Clone)]
pub struct RetainedD3d11Device {
    device: ID3D11Device,
}

// SAFETY: `RetainedD3d11Device::from_raw` rejects devices created with
// `D3D11_CREATE_DEVICE_SINGLETHREADED`, so the retained `ID3D11Device` is
// thread-safe (free-threaded) for COM refcounting and device methods.
unsafe impl Send for RetainedD3d11Device {}
unsafe impl Sync for RetainedD3d11Device {}

impl RetainedD3d11Device {
    /// Retain a COM reference to a live, thread-safe `ID3D11Device*` without taking
    /// ownership of the caller's reference. Returns `None` if `raw` is null or if
    /// the device was created with `D3D11_CREATE_DEVICE_SINGLETHREADED`.
    ///
    /// # Safety
    /// When non-null, `raw` must be a valid `ID3D11Device` COM interface pointer
    /// whose creation flags can be queried from the calling thread and that is safe
    /// to share across threads when `D3D11_CREATE_DEVICE_SINGLETHREADED` is not set.
    pub unsafe fn from_raw(raw: *mut c_void) -> Option<Self> {
        if raw.is_null() {
            return None;
        }
        let borrowed = std::mem::ManuallyDrop::new(unsafe { ID3D11Device::from_raw(raw) });
        let flags = unsafe { borrowed.GetCreationFlags() };
        if (flags & D3D11_CREATE_DEVICE_SINGLETHREADED.0) != 0 {
            return None;
        }
        Some(Self {
            device: ID3D11Device::clone(&borrowed),
        })
    }

    /// Query the DXGI adapter LUID of this retained D3D11 device.
    pub fn adapter_luid(&self) -> Result<AdapterLuid, D3d11InteropError> {
        d3d11_device_adapter_luid(&self.device)
    }
}

/// Enumerate DXGI adapters via `IDXGIFactory1::EnumAdapters1` and return the
/// raw DXGI index of the hardware adapter matching `target_luid`.
///
/// The returned index matches the numeric device string (`"0"`, `"1"`, ...)
/// that FFmpeg's D3D11VA backend passes via `atoi(device)` to
/// `IDXGIFactory2::EnumAdapters`. Software/WARP adapters are skipped.
pub fn dxgi_adapter_index_for_luid(
    target_luid: AdapterLuid,
) -> Result<Option<u32>, D3d11InteropError> {
    // SAFETY: `CreateDXGIFactory1` creates a fresh COM `IDXGIFactory1` instance.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }
        .map_err(|e| D3d11InteropError::Dxgi(format!("CreateDXGIFactory1: {e}")))?;
    let mut entries = Vec::new();
    for index in 0u32.. {
        // SAFETY: `factory` is a live `IDXGIFactory1` and `index` enumerates sequentially.
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(e) => {
                return Err(D3d11InteropError::Dxgi(format!(
                    "IDXGIFactory1::EnumAdapters1({index}): {e}"
                )));
            }
        };
        // SAFETY: `adapter` is a live `IDXGIAdapter1` returned by `EnumAdapters1`.
        let desc = unsafe { adapter.GetDesc1() }
            .map_err(|e| D3d11InteropError::Dxgi(format!("IDXGIAdapter1::GetDesc1: {e}")))?;
        let is_software = DXGI_ADAPTER_FLAG(desc.Flags as i32).contains(DXGI_ADAPTER_FLAG_SOFTWARE);
        entries.push(DxgiAdapterEntry {
            index,
            luid: AdapterLuid::new(desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart),
            is_software,
        });
    }
    Ok(find_dxgi_adapter_index_by_luid(&entries, target_luid))
}

fn d3d11_device_adapter_luid(device: &ID3D11Device) -> Result<AdapterLuid, D3d11InteropError> {
    let dxgi_device: IDXGIDevice = device
        .cast()
        .map_err(|e| D3d11InteropError::Dxgi(format!("QueryInterface(IDXGIDevice): {e}")))?;
    // SAFETY: `dxgi_device` is a live COM interface backed by `device`.
    let adapter = unsafe { dxgi_device.GetAdapter() }
        .map_err(|e| D3d11InteropError::Dxgi(format!("IDXGIDevice::GetAdapter: {e}")))?;
    // SAFETY: `adapter` is a live `IDXGIAdapter` returned by `GetAdapter`.
    let desc = unsafe { adapter.GetDesc() }
        .map_err(|e| D3d11InteropError::Dxgi(format!("IDXGIAdapter::GetDesc: {e}")))?;
    Ok(AdapterLuid::new(
        desc.AdapterLuid.HighPart,
        desc.AdapterLuid.LowPart,
    ))
}

/// Shared keep-alive pin so `D3d11CameraFrame` can be cloned across async GPU copies.
struct SharedOwner(#[allow(dead_code)] Mutex<Box<dyn Send>>);

/// One camera's D3D11VA decoded frame: an array texture plus the slice
/// index within the decode pool.
///
/// Retains the texture and pins the decode slice until staging completes.
#[derive(Clone)]
pub struct D3d11CameraFrame {
    pub(crate) texture: Option<ID3D11Texture2D>,
    pub(crate) slice: usize,
    _owner: Arc<SharedOwner>,
}

impl D3d11CameraFrame {
    /// Attach the owner that pins the decoded texture slice until staging completes.
    ///
    /// # Safety
    /// A non-null pointer must denote a live `ID3D11Texture2D` on the decode device.
    /// The owner must prevent reuse of the slice for the entire lifetime of this frame.
    pub unsafe fn from_raw(texture: *mut c_void, slice: usize, owner: impl Send + 'static) -> Self {
        let texture = (!texture.is_null()).then(|| {
            // The caller lends its COM reference; retain a reference for this frame.
            let borrowed =
                std::mem::ManuallyDrop::new(unsafe { ID3D11Texture2D::from_raw(texture) });
            ID3D11Texture2D::clone(&borrowed)
        });
        Self {
            texture,
            slice,
            _owner: Arc::new(SharedOwner(Mutex::new(Box::new(owner)))),
        }
    }

    /// Query the pixel format (`Nv12` or `P010`) of this frame's D3D11 texture.
    pub fn pixel_format(&self) -> Result<GpuPixelFormat, D3d11InteropError> {
        let src = self
            .texture
            .as_ref()
            .ok_or_else(|| D3d11InteropError::StagingCopy("null source texture".into()))?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { src.GetDesc(&mut desc) };
        match desc.Format {
            DXGI_FORMAT_NV12 => Ok(GpuPixelFormat::Nv12),
            DXGI_FORMAT_P010 => Ok(GpuPixelFormat::P010),
            other => Err(D3d11InteropError::StagingCopy(format!(
                "unsupported D3D11 source DXGI format: {}",
                other.0
            ))),
        }
    }
}

/// Errors from D3D11VA interop.
#[derive(Debug, Error)]
pub enum D3d11InteropError {
    /// A Direct3D 11 or shared-resource operation failed.
    #[error("D3D11: {0}")]
    D3d11(String),

    /// A DXGI operation failed.
    #[error("DXGI: {0}")]
    Dxgi(String),

    /// The active wgpu backend is not DirectX 12.
    #[error("wgpu backend is not DX12")]
    NotDx12,

    /// Staging pool configuration or copy validation failed.
    #[error("staging copy failed: {0}")]
    StagingCopy(String),
}

impl From<windows::core::Error> for D3d11InteropError {
    fn from(e: windows::core::Error) -> Self {
        Self::D3d11(e.to_string())
    }
}

/// Checked byte size of one semi-planar 4:2:0 frame set across per-camera extents and formats.
fn staging_frame_bytes(
    sizes: &[(u32, u32)],
    pixel_formats: &[GpuPixelFormat],
) -> Result<usize, String> {
    if sizes.len() != pixel_formats.len() {
        return Err(format!(
            "camera format count ({}) does not match stream count ({})",
            pixel_formats.len(),
            sizes.len()
        ));
    }
    sizes
        .iter()
        .zip(pixel_formats)
        .try_fold(0usize, |total, (&(width, height), &format)| {
            let y = (width as usize).checked_mul(height as usize);
            let chroma = (width as usize / 2)
                .checked_mul(height as usize / 2)
                .and_then(|n| n.checked_mul(2));
            y.zip(chroma)
                .and_then(|(y, uv)| y.checked_add(uv))
                .and_then(|n| n.checked_mul(format.bytes_per_sample()))
                .and_then(|n| total.checked_add(n))
                .ok_or_else(|| "D3D11 staging image byte size overflow".into())
        })
}

/// Shared per-slot DX12-to-D3D11 read-completion tracker for one [`D3d11StagingPool`].
#[derive(Clone)]
pub struct D3d11SlotSync {
    queue: wgpu::Queue,
    state: Arc<Mutex<SlotSyncState>>,
}

struct SlotSyncState {
    dx12_read_fence: Option<(ID3D12Fence, u64)>,
    slot_fence_values: Vec<u64>,
    slot_submissions: Vec<Option<wgpu::SubmissionIndex>>,
    slot_needs_full_drain: Vec<bool>,
    slot_generations: Vec<u64>,
}

impl D3d11SlotSync {
    fn new(queue: wgpu::Queue, n_slots: usize) -> Self {
        Self {
            queue,
            state: Arc::new(Mutex::new(SlotSyncState {
                dx12_read_fence: None,
                slot_fence_values: vec![0; n_slots],
                slot_submissions: vec![None; n_slots],
                slot_needs_full_drain: vec![false; n_slots],
                slot_generations: vec![0; n_slots],
            })),
        }
    }

    /// Record that DX12 work reading `slot` has been submitted on the wgpu queue.
    pub fn mark_slot_read(&self, slot: usize) -> Result<(), D3d11InteropError> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if slot >= state.slot_fence_values.len() {
            return Err(D3d11InteropError::StagingCopy(
                "invalid D3D11 staging slot index".into(),
            ));
        }
        state.slot_generations[slot] = state.slot_generations[slot].wrapping_add(1);
        if let Some((fence, next_value)) = state.dx12_read_fence.as_mut() {
            *next_value += 1;
            let value = *next_value;
            // SAFETY: `queue` is DX12-backed; signaling on `as_raw()` orders after prior submits.
            let Some(hal_queue) = (unsafe { self.queue.as_hal::<wgpu::hal::api::Dx12>() }) else {
                state.slot_needs_full_drain[slot] = true;
                state.slot_fence_values[slot] = 0;
                return Err(D3d11InteropError::NotDx12);
            };
            if let Err(e) = unsafe { hal_queue.as_raw().Signal(&*fence, value) } {
                state.slot_needs_full_drain[slot] = true;
                state.slot_fence_values[slot] = 0;
                return Err(e.into());
            }
            state.slot_fence_values[slot] = value;
            state.slot_submissions[slot] = None;
        } else {
            // Submit an empty fence marker while holding the lock so concurrent
            // readers of the same slot always advance strictly monotonically.
            let sub = self.queue.submit(std::iter::empty());
            state.slot_submissions[slot] = Some(sub);
        }
        Ok(())
    }
}

/// GPU-side D3D11 <-> DX12 shared-fence synchronization state.
struct SharedFenceSync {
    context4: ID3D11DeviceContext4,
    /// D3D11 -> DX12 copy-completion fence (D3D11 signals after copy; DX12 waits).
    d3d11_copy_fence: ID3D11Fence,
    dx12_copy_fence: ID3D12Fence,
    /// DX12 -> D3D11 read-completion fence (D3D11 side; DX12 side lives in `D3d11SlotSync`).
    d3d11_read_fence: ID3D11Fence,
    /// Auto-reset Win32 event for sleeping on `d3d11_copy_fence` without CPU spin
    /// or `ID3D11Multithread` lock contention.
    copy_event: OwnedHandle,
    next_copy_value: u64,
    /// Source frames pinned until `d3d11_copy_fence` reaches their signaled value.
    in_flight_copies: VecDeque<(u64, Vec<D3d11CameraFrame>)>,
    /// Source frames whose copy commands were enqueued before a fence `Signal` failure.
    /// Held until device removal (or leaked on drop while the device is alive) so FFmpeg
    /// cannot recycle surfaces that the D3D11 command stream may still read.
    untracked_pins: Vec<Vec<D3d11CameraFrame>>,
}

impl SharedFenceSync {
    fn reap_completed(&mut self, device: &ID3D11Device) -> Result<(), D3d11InteropError> {
        if self.in_flight_copies.is_empty() && self.untracked_pins.is_empty() {
            return Ok(());
        }
        // SAFETY: `GetCompletedValue` is free-threaded on `ID3D11Fence` and returns
        // `u64::MAX` if the D3D11 device was removed.
        let completed = unsafe { self.d3d11_copy_fence.GetCompletedValue() };
        if completed == u64::MAX || unsafe { device.GetDeviceRemovedReason() }.is_err() {
            self.in_flight_copies.clear();
            self.untracked_pins.clear();
            return Err(D3d11InteropError::D3d11(
                "D3D11 device removed while staging frames".into(),
            ));
        }
        while self
            .in_flight_copies
            .front()
            .is_some_and(|&(val, _)| val <= completed)
        {
            self.in_flight_copies.pop_front();
        }
        Ok(())
    }

    fn wait_for_copy_value(&self, target: u64, timeout_ms: u32) -> Result<(), D3d11InteropError> {
        let deadline = (timeout_ms != INFINITE).then(|| {
            std::time::Instant::now() + std::time::Duration::from_millis(u64::from(timeout_ms))
        });
        loop {
            // SAFETY: `GetCompletedValue` is free-threaded on `ID3D11Fence`.
            let completed = unsafe { self.d3d11_copy_fence.GetCompletedValue() };
            if completed == u64::MAX {
                return Err(D3d11InteropError::D3d11(
                    "D3D11 device removed during copy fence wait".into(),
                ));
            }
            if completed >= target {
                return Ok(());
            }
            let wait_ms = match deadline {
                None => INFINITE,
                Some(end) => {
                    let remaining = end.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        return Err(D3d11InteropError::StagingCopy(format!(
                            "D3D11 copy fence wait timed out at {completed} < {target}"
                        )));
                    }
                    u32::try_from(remaining.as_millis())
                        .unwrap_or(u32::MAX - 1)
                        .max(1)
                }
            };
            // SAFETY: `copy_event` is an owned auto-reset Win32 event and `d3d11_copy_fence` is live.
            unsafe {
                let _ = ResetEvent(self.copy_event.0);
                self.d3d11_copy_fence
                    .SetEventOnCompletion(target, self.copy_event.0)?;
            }
            let status = unsafe { WaitForSingleObject(self.copy_event.0, wait_ms) };
            let after = unsafe { self.d3d11_copy_fence.GetCompletedValue() };
            if after == u64::MAX {
                return Err(D3d11InteropError::D3d11(
                    "D3D11 device removed during copy fence wait".into(),
                ));
            }
            if after >= target {
                return Ok(());
            }
            if status != WAIT_OBJECT_0 {
                return Err(D3d11InteropError::StagingCopy(format!(
                    "D3D11 copy fence wait did not complete (status {:#x}, completed {after} < {target})",
                    status.0
                )));
            }
            // A late event from an earlier timed-out target woke the event; keep waiting until
            // `after >= target` or the overall deadline expires.
        }
    }

    fn drain_all(
        &mut self,
        device: &ID3D11Device,
        timeout_ms: u32,
    ) -> Result<(), D3d11InteropError> {
        self.reap_completed(device)?;
        if let Some(&(last_val, _)) = self.in_flight_copies.back() {
            let res = self.wait_for_copy_value(last_val, timeout_ms);
            // Release only pins whose completion is confirmed (or all if device was removed).
            let _ = self.reap_completed(device);
            return res;
        }
        Ok(())
    }
}

enum CopySync {
    SharedFence(SharedFenceSync),
    EventQuery(ID3D11Query),
}

/// Lazily-initialized D3D11 staging resources.
///
/// Created on the first `stage_frames` call using the device obtained from
/// the source texture, so all D3D11 operations stay on a single device.
struct StagingState {
    /// FFmpeg's D3D11 device that owns the decode pool and the staging
    /// textures. `stage_frames` rejects source frames from any other device:
    /// a cross-device `CopySubresourceRegion` faults the GPU.
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    staging: Vec<ID3D11Texture2D>,
    _wgpu_textures: Vec<wgpu::Texture>,
    y_views: Vec<wgpu::TextureView>,
    uv_views: Vec<wgpu::TextureView>,
    sync: CopySync,
}

impl Drop for StagingState {
    fn drop(&mut self) {
        if let CopySync::SharedFence(sync) = &mut self.sync {
            if let Err(e) = sync.drain_all(&self.device, DROP_DRAIN_TIMEOUT_MS) {
                log::warn!("D3D11VA staging pool drop drain: {e}");
            }
            let device_alive = unsafe { self.device.GetDeviceRemovedReason() }.is_ok();
            if device_alive
                && (!sync.in_flight_copies.is_empty() || !sync.untracked_pins.is_empty())
            {
                log::error!(
                    "D3D11VA staging pool dropped with {} unconfirmed copy batches on a live device; preserving source pins",
                    sync.in_flight_copies.len() + sync.untracked_pins.len()
                );
                std::mem::forget(std::mem::take(&mut sync.in_flight_copies));
                std::mem::forget(std::mem::take(&mut sync.untracked_pins));
            }
        }
    }
}

fn event_query_ready(
    context: &ID3D11DeviceContext,
    event_query: &ID3D11Query,
) -> Result<bool, D3d11InteropError> {
    let mut done = 0i32;
    let hr = unsafe {
        (Interface::vtable(context).GetData)(
            Interface::as_raw(context),
            Interface::as_raw(event_query),
            (&mut done as *mut i32).cast::<c_void>(),
            std::mem::size_of::<i32>() as u32,
            D3D11_ASYNC_GETDATA_DONOTFLUSH.0 as u32,
        )
    };
    if hr.is_err() {
        return Err(D3d11InteropError::StagingCopy(format!(
            "GetData failed: HRESULT {:#x}",
            hr.0
        )));
    }
    Ok(hr == S_OK && done != 0)
}

/// Create a paired shared D3D11/D3D12 fence on `device5` and `wgpu_device`.
fn create_shared_fence_pair(
    device5: &ID3D11Device5,
    wgpu_device: &wgpu::Device,
) -> Result<(ID3D11Fence, ID3D12Fence), D3d11InteropError> {
    use wgpu::hal::api::Dx12;

    let d3d11_fence: ID3D11Fence = unsafe {
        let mut fence = None;
        device5.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut fence)?;
        fence.ok_or_else(|| D3d11InteropError::D3d11("CreateFence returned None".into()))?
    };
    let shared_handle = OwnedHandle(unsafe {
        d3d11_fence.CreateSharedHandle(None, GENERIC_ALL.0, PCWSTR::null())?
    });
    let dx12_fence: ID3D12Fence = {
        let hal_device = unsafe {
            wgpu_device
                .as_hal::<Dx12>()
                .ok_or(D3d11InteropError::NotDx12)?
        };
        let mut fence: Option<ID3D12Fence> = None;
        unsafe {
            hal_device
                .raw_device()
                .OpenSharedHandle(shared_handle.0, &mut fence)?;
        }
        fence.ok_or_else(|| {
            D3d11InteropError::D3d11("OpenSharedHandle(ID3D12Fence) returned None".into())
        })?
    };
    Ok((d3d11_fence, dx12_fence))
}

fn try_create_shared_fence_sync(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    wgpu_device: &wgpu::Device,
    slot_sync: &D3d11SlotSync,
) -> Result<SharedFenceSync, D3d11InteropError> {
    let device5: ID3D11Device5 = device.cast()?;
    let context4: ID3D11DeviceContext4 = context.cast()?;
    let (d3d11_copy_fence, dx12_copy_fence) = create_shared_fence_pair(&device5, wgpu_device)?;
    let (d3d11_read_fence, dx12_read_fence) = create_shared_fence_pair(&device5, wgpu_device)?;
    let copy_event = OwnedHandle(unsafe { CreateEventW(None, false, false, PCWSTR::null())? });
    slot_sync
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .dx12_read_fence = Some((dx12_read_fence, 0));
    Ok(SharedFenceSync {
        context4,
        d3d11_copy_fence,
        dx12_copy_fence,
        d3d11_read_fence,
        copy_event,
        next_copy_value: 0,
        in_flight_copies: VecDeque::with_capacity(MAX_IN_FLIGHT_COPIES),
        untracked_pins: Vec::new(),
    })
}

/// NV12/P010 staging pool for D3D11VA -> wgpu zero-copy.
///
/// Each frame slot holds one texture per camera, at that camera's extent.
/// Textures are imported into wgpu with pre-built Y and UV plane views.
///
/// The pool is constructed lightweight; the D3D11 device and staging
/// textures are created lazily on the first `stage_frames` call by
/// extracting FFmpeg's own device from the source texture. This ensures
/// `CopySubresourceRegion` never crosses device boundaries, which would
/// hang on NVIDIA hardware.
pub struct D3d11StagingPool {
    /// wgpu device and queue, needed for DX12 shared-handle import and GPU-side fence sync.
    wgpu_device: wgpu::Device,
    wgpu_queue: wgpu::Queue,
    /// DXGI adapter LUID of `wgpu_device`; FFmpeg's D3D11 decode device must match it.
    dx12_adapter_luid: AdapterLuid,
    source_sizes: Vec<(u32, u32)>,
    /// Number of complete frame-set slots.
    n_slots: usize,
    /// Per-camera pixel formats (NV12 8-bit or P010 10-bit).
    pixel_formats: Vec<GpuPixelFormat>,
    /// Shared per-slot DX12 read-completion tracker.
    slot_sync: D3d11SlotSync,
    /// Lazily initialized on first `stage_frames` call.
    state: Option<StagingState>,
}

impl D3d11StagingPool {
    /// Whether shared staging textures have been allocated on the bound D3D11 device.
    pub fn is_allocated(&self) -> bool {
        self.state.is_some()
    }

    /// Create a staging pool that binds to FFmpeg's D3D11 device either eagerly
    /// via [`Self::init_with_retained_device`] or lazily on the first `stage_frames` call.
    ///
    /// Validates the backend, dimensions, per-camera formats, and capacity without allocating textures.
    pub fn new(
        gpu: &GpuContext,
        source_sizes: &[(u32, u32)],
        n_slots: usize,
        pixel_formats: &[GpuPixelFormat],
    ) -> Result<Self, D3d11InteropError> {
        if !gpu.is_dx12() {
            return Err(D3d11InteropError::NotDx12);
        }
        if gpu.is_software_adapter() {
            return Err(D3d11InteropError::Dxgi(
                "DX12 adapter is a software renderer (WARP); D3D11VA zero-copy requires a hardware GPU".into(),
            ));
        }
        let dx12_adapter_luid = gpu.dx12_adapter_luid().ok_or(D3d11InteropError::NotDx12)?;

        if source_sizes.is_empty()
            || pixel_formats.len() != source_sizes.len()
            || source_sizes
                .iter()
                .any(|&(w, h)| w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0)
            || n_slots == 0
            || n_slots.checked_mul(source_sizes.len()).is_none()
        {
            return Err(D3d11InteropError::StagingCopy(
                "invalid staging dimensions, formats, or capacity".into(),
            ));
        }

        let features = gpu.device().features();
        for (camera, &pixel_format) in pixel_formats.iter().enumerate() {
            if !features.contains(pixel_format.wgpu_format().required_features()) {
                return Err(D3d11InteropError::StagingCopy(format!(
                    "device does not support shared {pixel_format:?} textures for camera {camera}"
                )));
            }
        }

        staging_frame_bytes(source_sizes, pixel_formats)
            .and_then(|bytes| {
                bytes
                    .checked_mul(n_slots)
                    .ok_or_else(|| "D3D11 staging capacity overflow".into())
            })
            .map_err(D3d11InteropError::StagingCopy)?;

        Ok(Self {
            wgpu_device: gpu.device().clone(),
            wgpu_queue: gpu.queue().clone(),
            dx12_adapter_luid,
            source_sizes: source_sizes.to_vec(),
            n_slots,
            pixel_formats: pixel_formats.to_vec(),
            slot_sync: D3d11SlotSync::new(gpu.queue().clone(), n_slots),
            state: None,
        })
    }

    /// Clone a lightweight handle for notifying this pool when DX12 reads complete on a slot.
    pub fn slot_sync(&self) -> D3d11SlotSync {
        self.slot_sync.clone()
    }

    /// Record that DX12 work reading `slot` has been submitted on the wgpu queue.
    pub fn mark_slot_read(&self, slot: usize) -> Result<(), D3d11InteropError> {
        self.slot_sync.mark_slot_read(slot)
    }

    /// Wait for all in-flight asynchronous D3D11 staging copies to finish and release their sources.
    pub fn drain_in_flight_copies(&mut self) -> Result<(), D3d11InteropError> {
        if let Some(state) = self.state.as_mut()
            && let CopySync::SharedFence(sync) = &mut state.sync
        {
            sync.drain_all(&state.device, DROP_DRAIN_TIMEOUT_MS)?;
        }
        Ok(())
    }

    /// Whether staging textures are already allocated and bound to `device`.
    pub fn matches_retained_device(&self, device: &RetainedD3d11Device) -> bool {
        self.state.as_ref().is_some_and(|state| {
            Interface::as_raw(&state.device) == Interface::as_raw(&device.device)
        })
    }

    /// Eagerly allocate staging textures and wgpu DX12 imports on `device`,
    /// matching FFmpeg's shared D3D11VA decode device so VRAM allocation runs
    /// during lookahead preflight before opening output files.
    pub fn init_with_retained_device(
        &mut self,
        device: &RetainedD3d11Device,
    ) -> Result<(), D3d11InteropError> {
        if let Some(state) = &self.state {
            if Interface::as_raw(&state.device) == Interface::as_raw(&device.device) {
                return Ok(());
            }
            // Different D3D11 device (e.g., a new source on a reused Session):
            // drain pending D3D11 copies and DX12 reads, drop the prior pool
            // state, and reset slot_sync so the new fences start cleanly at 0.
            self.drain_in_flight_copies()?;
            let _ = self.wgpu_device.poll(wgpu::PollType::wait_indefinitely());
            self.state = None;
            self.slot_sync = D3d11SlotSync::new(self.wgpu_queue.clone(), self.n_slots);
        }
        self.init_with_device(device.device.clone())
    }

    /// Initialize staging resources using FFmpeg's D3D11 device.
    ///
    /// Extracts the device from `src_texture` via `ID3D11DeviceChild::GetDevice`,
    /// then creates staging textures and wgpu imports on that device.
    fn ensure_initialized(
        &mut self,
        src_texture: &ID3D11Texture2D,
    ) -> Result<(), D3d11InteropError> {
        if self.state.is_some() {
            return Ok(());
        }

        // Get FFmpeg's D3D11 device from the source texture.
        //
        // ID3D11Texture2D derefs to ID3D11Resource derefs to ID3D11DeviceChild,
        // so GetDevice is callable directly. It returns the device that created
        // this texture, which is FFmpeg's D3D11VA device. Creating staging
        // textures on this same device ensures CopySubresourceRegion stays
        // within one device.
        let device = unsafe { src_texture.GetDevice()? };
        self.init_with_device(device)
    }

    fn init_with_device(&mut self, device: ID3D11Device) -> Result<(), D3d11InteropError> {
        // Verify FFmpeg's D3D11 device lives on the same DXGI adapter as wgpu's
        // DX12 device before attempting OpenSharedHandle (cross-adapter NT handles
        // fail with E_HANDLE / 0x80070006 on hybrid-graphics laptops).
        let d3d11_luid = d3d11_device_adapter_luid(&device)?;
        if d3d11_luid != self.dx12_adapter_luid {
            log::warn!(
                "D3D11VA staging pool adapter LUID mismatch: D3D11 device is {d3d11_luid}, \
                 DX12 render device is {}; cross-adapter shared handles are unsupported",
                self.dx12_adapter_luid
            );
            return Err(D3d11InteropError::Dxgi(format!(
                "D3D11 decode adapter LUID ({d3d11_luid}) does not match DX12 render adapter LUID ({})",
                self.dx12_adapter_luid
            )));
        }

        // Enable multithread protection on FFmpeg's device. FFmpeg's decode
        // threads and our staging thread share the immediate context. D3D11
        // immediate contexts are single-threaded by default; this adds an
        // internal critical section that serializes access.
        let multithread: ID3D11Multithread = device.cast()?;
        // Returns the previous state; we don't need it.
        let _ = unsafe { multithread.SetMultithreadProtected(true) };

        let context = unsafe { device.GetImmediateContext()? };

        log::info!("D3D11VA staging pool: using FFmpeg's device with multithread protection");

        // Create staging textures with shared handles on FFmpeg's device.
        let base_desc = D3D11_TEXTURE2D_DESC {
            Width: 0,
            Height: 0,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_NV12,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: 0,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0)
                as u32,
        };

        let n = self.n_slots * self.source_sizes.len();
        let mut staging_textures: Vec<ID3D11Texture2D> = Vec::with_capacity(n);
        let mut wgpu_textures: Vec<wgpu::Texture> = Vec::with_capacity(n);
        let mut y_views: Vec<wgpu::TextureView> = Vec::with_capacity(n);
        let mut uv_views: Vec<wgpu::TextureView> = Vec::with_capacity(n);

        let bytes_per_frame = staging_frame_bytes(&self.source_sizes, &self.pixel_formats)
            .map_err(D3d11InteropError::StagingCopy)?;
        let total_mb = (bytes_per_frame * self.n_slots) as f64 / (1024.0 * 1024.0);

        for i in 0..n {
            let camera = i % self.source_sizes.len();
            let (width, height) = self.source_sizes[camera];
            let pixel_format = self.pixel_formats[camera];
            let dxgi_format = match pixel_format {
                GpuPixelFormat::P010 => DXGI_FORMAT_P010,
                _ => DXGI_FORMAT_NV12,
            };
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                Format: dxgi_format,
                ..base_desc
            };
            let per_slot_mb =
                width as f64 * height as f64 * 1.5 * pixel_format.bytes_per_sample() as f64
                    / (1024.0 * 1024.0);
            let staging: ID3D11Texture2D = unsafe {
                let mut tex = None;
                device
                    .CreateTexture2D(&desc, None, Some(&mut tex))
                    .map_err(|e| {
                        D3d11InteropError::D3d11(format!(
                            "staging VRAM allocation failed at slot {i}/{n} \
                             (~{per_slot_mb:.0} MB/slot, ~{total_mb:.0} MB total). \
                             Reduce --lookahead or use --no-zero-copy. ({e})"
                        ))
                    })?;
                tex.ok_or_else(|| {
                    D3d11InteropError::D3d11(format!(
                        "CreateTexture2D returned None at slot {i}/{n}"
                    ))
                })?
            };

            // The NT handle is needed only during DX12 import and is closed on drop.
            let dxgi_resource: IDXGIResource1 = staging.cast()?;
            let handle = OwnedHandle(unsafe {
                dxgi_resource.CreateSharedHandle(None, GENERIC_ALL.0, PCWSTR::null())?
            });

            // Import into wgpu via DX12 HAL. create_texture_from_hal can panic
            // through wgpu's uncaptured-error handler on a bad/post-OOM device
            // state, so guard it with catch_unwind (mirrors VramPool::new).
            let import_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                import_d3d11_shared_handle(
                    &self.wgpu_device,
                    handle.0,
                    width,
                    height,
                    pixel_format.wgpu_format(),
                )
            }));
            drop(handle);
            let wgpu_texture = match import_result {
                Ok(Ok(tex)) => tex,
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    return Err(D3d11InteropError::D3d11(format!(
                        "staging texture import (wgpu) failed at slot {i}/{n} \
                         (~{per_slot_mb:.0} MB/slot, ~{total_mb:.0} MB total). \
                         Reduce --lookahead or use --no-zero-copy."
                    )));
                }
            };

            // Create Y/UV plane views (R8/Rg8 for NV12, R16/Rg16 for P010).
            let y_view = wgpu_texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(&format!("d3d11_y_{i}")),
                format: Some(pixel_format.y_format()),
                dimension: None,
                aspect: wgpu::TextureAspect::Plane0,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                usage: None,
            });
            let uv_view = wgpu_texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(&format!("d3d11_uv_{i}")),
                format: Some(pixel_format.uv_format()),
                dimension: None,
                aspect: wgpu::TextureAspect::Plane1,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                usage: None,
            });

            staging_textures.push(staging);
            wgpu_textures.push(wgpu_texture);
            y_views.push(y_view);
            uv_views.push(uv_view);
        }

        let sync = match try_create_shared_fence_sync(
            &device,
            &context,
            &self.wgpu_device,
            &self.slot_sync,
        ) {
            Ok(fence_sync) => {
                log::info!(
                    "D3D11VA staging pool ready: {:?} {:?}, {} frame slots (shared GPU fences)",
                    self.source_sizes,
                    self.pixel_formats,
                    self.n_slots
                );
                CopySync::SharedFence(fence_sync)
            }
            Err(e) => {
                log::warn!(
                    "D3D11VA shared GPU fences unavailable ({e}); falling back to D3D11 event query + per-slot DX12 submission sync"
                );
                let query_desc = D3D11_QUERY_DESC {
                    Query: D3D11_QUERY_EVENT,
                    MiscFlags: 0,
                };
                let event_query: ID3D11Query = unsafe {
                    let mut query = None;
                    device.CreateQuery(&query_desc, Some(&mut query))?;
                    query.ok_or_else(|| {
                        D3d11InteropError::D3d11("CreateQuery returned None".into())
                    })?
                };
                CopySync::EventQuery(event_query)
            }
        };

        self.state = Some(StagingState {
            device,
            context,
            staging: staging_textures,
            _wgpu_textures: wgpu_textures,
            y_views,
            uv_views,
            sync,
        });

        Ok(())
    }

    /// Whether `frame` lives on the same D3D11 device this staging pool has bound to
    /// (always `true` before lazy initialization).
    pub fn matches_source_device(
        &self,
        frame: &D3d11CameraFrame,
    ) -> Result<bool, D3d11InteropError> {
        let Some(state) = &self.state else {
            return Ok(true);
        };
        let source = frame
            .texture
            .as_ref()
            .ok_or_else(|| D3d11InteropError::StagingCopy("null source texture".into()))?;
        Ok(unsafe { source.GetDevice()? } == state.device)
    }

    /// Stage one complete frame set into `slot` and synchronize D3D11 <-> DX12 ownership.
    ///
    /// All sources must belong to the same decode device. Source textures may be
    /// decoder-aligned, but only each camera's configured image extent is copied.
    ///
    /// With D3D11.4 shared fences, both prior-read slot reuse and D3D11 -> DX12
    /// handoff execute asynchronously on the GPU, while source slices remain pinned
    /// until their D3D11 copy fence signals (bounded to `MAX_IN_FLIGHT_COPIES`).
    pub fn stage_frames(
        &mut self,
        frames: &[D3d11CameraFrame],
        slot: usize,
    ) -> Result<(), D3d11InteropError> {
        use wgpu::hal::api::Dx12;

        if slot >= self.n_slots || frames.len() != self.source_sizes.len() {
            return Err(D3d11InteropError::StagingCopy(
                "invalid frame slot or camera count".into(),
            ));
        }
        let sources: Vec<_> = frames
            .iter()
            .map(|frame| {
                frame
                    .texture
                    .as_ref()
                    .ok_or_else(|| D3d11InteropError::StagingCopy("null source texture".into()))
            })
            .collect::<Result<_, _>>()?;
        unsafe {
            let device = if let Some(state) = &self.state {
                state.device.clone()
            } else {
                sources[0].GetDevice()?
            };
            // Validate the entire batch before allocating or issuing any GPU copies.
            for (camera, (&src, frame)) in sources.iter().zip(frames).enumerate() {
                if Interface::as_raw(&src.GetDevice()?) != Interface::as_raw(&device) {
                    return Err(D3d11InteropError::StagingCopy(
                        "source frame is on a different D3D11 device than the staging pool; the decoders must share one hw device".into()
                    ));
                }
                let mut desc = D3D11_TEXTURE2D_DESC::default();
                src.GetDesc(&mut desc);
                validate_source(
                    &desc,
                    frame.slice,
                    self.source_sizes[camera],
                    self.pixel_formats[camera],
                )?;
            }
            self.ensure_initialized(sources[0])?;
            let state = self.state.as_mut().unwrap();
            let max_in_flight = self.n_slots.clamp(1, MAX_IN_FLIGHT_COPIES);

            // 1. Synchronize against DX12's prior read of THIS slot only (never stalling
            //    on fresh slots or unrelated in-flight DX12 frames), and bound pinned sources.
            loop {
                let drain_gen = {
                    let s = self
                        .slot_sync
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    s.slot_needs_full_drain[slot].then_some(s.slot_generations[slot])
                };
                let Some(seen_gen) = drain_gen else {
                    break;
                };
                self.wgpu_device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|e| {
                        D3d11InteropError::StagingCopy(format!("DX12 slot drain wait failed: {e}"))
                    })?;
                let mut s = self
                    .slot_sync
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if s.slot_generations[slot] == seen_gen {
                    s.slot_needs_full_drain[slot] = false;
                    s.slot_submissions[slot] = None;
                    break;
                }
            }
            match &mut state.sync {
                CopySync::SharedFence(sync) => {
                    sync.reap_completed(&state.device)?;
                    while sync.in_flight_copies.len() >= max_in_flight {
                        let oldest = sync.in_flight_copies.front().expect("non-empty").0;
                        sync.wait_for_copy_value(oldest, INFINITE)?;
                        sync.reap_completed(&state.device)?;
                    }
                    let required_read = self
                        .slot_sync
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .slot_fence_values[slot];
                    if required_read > 0 {
                        let completed_read = sync.d3d11_read_fence.GetCompletedValue();
                        if completed_read == u64::MAX {
                            return Err(D3d11InteropError::D3d11(
                                "DX12/D3D11 read fence reports device removed".into(),
                            ));
                        }
                        if completed_read < required_read {
                            // GPU-side wait on D3D11 queue until DX12 finishes reading `slot`.
                            sync.context4.Wait(&sync.d3d11_read_fence, required_read)?;
                        }
                    }
                }
                CopySync::EventQuery(_) => loop {
                    let pending = {
                        let s = self
                            .slot_sync
                            .state
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        s.slot_submissions[slot]
                            .clone()
                            .map(|sub| (sub, s.slot_generations[slot]))
                    };
                    let Some((sub, seen_gen)) = pending else {
                        break;
                    };
                    self.wgpu_device
                        .poll(wgpu::PollType::Wait {
                            submission_index: Some(sub),
                            timeout: None,
                        })
                        .map_err(|e| {
                            D3d11InteropError::StagingCopy(format!(
                                "DX12 slot submission wait failed: {e}"
                            ))
                        })?;
                    let mut s = self
                        .slot_sync
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if s.slot_generations[slot] == seen_gen {
                        s.slot_submissions[slot] = None;
                        break;
                    }
                },
            }

            // 2. Enqueue per-camera D3D11 texture copies into `slot`.
            for (camera, (&src, frame)) in sources.iter().zip(frames).enumerate() {
                let (width, height) = self.source_sizes[camera];
                let region = D3D11_BOX {
                    left: 0,
                    top: 0,
                    front: 0,
                    right: width,
                    bottom: height,
                    back: 1,
                };
                state.context.CopySubresourceRegion(
                    &state.staging[slot * frames.len() + camera],
                    0,
                    0,
                    0,
                    0,
                    src,
                    frame.slice as u32,
                    Some(&region),
                );
            }

            // 3. Hand off staged textures from D3D11 to DX12.
            match &mut state.sync {
                CopySync::SharedFence(sync) => {
                    sync.next_copy_value += 1;
                    let value = sync.next_copy_value;
                    if let Err(e) = sync.context4.Signal(&sync.d3d11_copy_fence, value) {
                        state.context.Flush();
                        if state.device.GetDeviceRemovedReason().is_ok() {
                            sync.untracked_pins.push(frames.to_vec());
                        }
                        return Err(e.into());
                    }
                    state.context.Flush();
                    // Pin source slices until `d3d11_copy_fence` reaches `value`.
                    sync.in_flight_copies.push_back((value, frames.to_vec()));
                    // Enqueue GPU-side wait on wgpu's DX12 queue before any render/compute
                    // submission can sample `slot`.
                    let hal_queue = self
                        .wgpu_queue
                        .as_hal::<Dx12>()
                        .ok_or(D3d11InteropError::NotDx12)?;
                    hal_queue.as_raw().Wait(&sync.dx12_copy_fence, value)?;
                }
                CopySync::EventQuery(event_query) => {
                    state.context.End(&*event_query);
                    state.context.Flush();
                    // Keep the decoded slices pinned while the query is pending.
                    // The caller publishes the slot only after the complete set is ready.
                    while !event_query_ready(&state.context, event_query)? {
                        std::thread::yield_now();
                    }
                }
            }
        }

        Ok(())
    }

    /// Plane views for one staged frame set, in camera order.
    pub fn views(&self, slot: usize) -> Option<Vec<(wgpu::TextureView, wgpu::TextureView)>> {
        let state = self.state.as_ref()?;
        if slot >= self.n_slots {
            return None;
        }
        let first = slot * self.source_sizes.len();
        Some(
            (first..first + self.source_sizes.len())
                .map(|i| (state.y_views[i].clone(), state.uv_views[i].clone()))
                .collect(),
        )
    }

    /// Frame slot assigned round-robin after reducing the full-width sequence number.
    pub fn slot(&self, sequence: u64) -> usize {
        (sequence % self.n_slots as u64) as usize
    }

    /// Whether this staging pool matches the given camera extents, slot count, and per-camera pixel formats.
    pub fn matches(&self, sizes: &[(u32, u32)], slots: usize, formats: &[GpuPixelFormat]) -> bool {
        self.source_sizes == sizes && self.n_slots == slots && self.pixel_formats == formats
    }
}

/// Import a D3D11 shared handle into wgpu as an NV12/P010 texture.
///
/// # Safety
/// `handle` must be a valid NT shared handle from `CreateSharedHandle`.
unsafe fn import_d3d11_shared_handle(
    device: &wgpu::Device,
    handle: HANDLE,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> Result<wgpu::Texture, D3d11InteropError> {
    use wgpu::hal::api::Dx12;

    // Open the shared handle as a D3D12 resource.
    let d3d12_resource: ID3D12Resource = {
        let hal_device_guard =
            unsafe { device.as_hal::<Dx12>().ok_or(D3d11InteropError::NotDx12)? };
        let raw_device = hal_device_guard.raw_device();
        let mut resource: Option<ID3D12Resource> = None;
        unsafe {
            raw_device.OpenSharedHandle(handle, &mut resource)?;
        }
        resource.ok_or_else(|| D3d11InteropError::D3d11("OpenSharedHandle returned None".into()))?
    };

    // Wrap the D3D12 resource in a wgpu HAL texture.
    let hal_texture = unsafe {
        wgpu::hal::dx12::Device::texture_from_raw(
            d3d12_resource,
            format,
            wgpu::TextureDimension::D2,
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            1, // mip levels
            1, // sample count
        )
    };

    let desc = wgpu::TextureDescriptor {
        label: Some("d3d11_staging"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    };

    // Wrap the HAL texture into a wgpu::Texture.
    let texture = unsafe { device.create_texture_from_hal::<Dx12>(hal_texture, &desc) };

    Ok(texture)
}

fn validate_source(
    desc: &D3D11_TEXTURE2D_DESC,
    slice: usize,
    (width, height): (u32, u32),
    format: GpuPixelFormat,
) -> Result<(), D3d11InteropError> {
    let expected_format = match format {
        GpuPixelFormat::P010 => DXGI_FORMAT_P010,
        _ => DXGI_FORMAT_NV12,
    };
    if desc.Width < width
        || desc.Height < height
        || desc.Format != expected_format
        || desc.MipLevels != 1
        || slice >= desc.ArraySize as usize
        || desc.SampleDesc.Count != 1
        || desc.SampleDesc.Quality != 0
    {
        return Err(D3d11InteropError::StagingCopy(
            "source texture extent, format, array slice or sample layout does not match its camera"
                .into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a DX12 adapter"]
    fn frame_slot_layout_and_invalid_batches_do_not_allocate_native_resources() {
        let Some(gpu) = crate::gpu::test_support::gpu_or_skip() else {
            return;
        };
        for sizes in [
            vec![(1920, 1080)],
            vec![(1920, 1080), (1280, 720)],
            vec![(1280, 720), (1920, 1080)],
        ] {
            let mut format_sets = vec![
                vec![GpuPixelFormat::Nv12; sizes.len()],
                vec![GpuPixelFormat::P010; sizes.len()],
            ];
            if sizes.len() == 2 {
                format_sets.push(vec![GpuPixelFormat::P010, GpuPixelFormat::Nv12]);
                format_sets.push(vec![GpuPixelFormat::Nv12, GpuPixelFormat::P010]);
            }
            for formats in format_sets {
                for capacity in [2, 7, 16] {
                    let mut pool = D3d11StagingPool::new(&gpu, &sizes, capacity, &formats).unwrap();
                    for sequence in [0, 1, 2, 17, u64::MAX] {
                        assert_eq!(pool.slot(sequence), (sequence % capacity as u64) as usize);
                    }
                    assert!(pool.matches(&sizes, capacity, &formats));
                    assert!(!pool.matches(&sizes, capacity + 1, &formats));
                    assert!(!pool.matches(&[(640, 480)], capacity, &formats));
                    let mut flipped = formats.clone();
                    flipped[0] = if flipped[0] == GpuPixelFormat::Nv12 {
                        GpuPixelFormat::P010
                    } else {
                        GpuPixelFormat::Nv12
                    };
                    assert!(!pool.matches(&sizes, capacity, &flipped));
                    let null_frames: Vec<_> = sizes
                        .iter()
                        .map(|_| unsafe { D3d11CameraFrame::from_raw(std::ptr::null_mut(), 0, ()) })
                        .collect();
                    // Null pointers are rejected before attempting to borrow a COM reference.
                    assert!(pool.stage_frames(&[], 0).is_err());
                    assert!(pool.stage_frames(&null_frames, capacity).is_err());
                    assert!(pool.stage_frames(&null_frames, 0).is_err());
                    assert!(pool.mark_slot_read(capacity).is_err());
                    assert!(pool.state.is_none());
                    assert!(pool.views(0).is_none());
                }
            }
        }
        for sizes in [vec![], vec![(0, 1080)], vec![(1920, 1079)]] {
            let formats = vec![GpuPixelFormat::Nv12; sizes.len()];
            assert!(D3d11StagingPool::new(&gpu, &sizes, 2, &formats).is_err());
        }
        assert!(
            D3d11StagingPool::new(&gpu, &[(1920, 1080); 2], 2, &[GpuPixelFormat::Nv12]).is_err()
        );
        for capacity in [0, usize::MAX] {
            assert!(
                D3d11StagingPool::new(
                    &gpu,
                    &[(1920, 1080); 2],
                    capacity,
                    &[GpuPixelFormat::P010; 2]
                )
                .is_err()
            );
        }
    }

    #[test]
    fn copy_region_accepts_decoder_padding_but_rejects_invalid_subresources() {
        for (format, dxgi) in [
            (GpuPixelFormat::Nv12, DXGI_FORMAT_NV12),
            (GpuPixelFormat::P010, DXGI_FORMAT_P010),
        ] {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 1920,
                Height: 1088,
                MipLevels: 1,
                ArraySize: 8,
                Format: dxgi,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            assert!(validate_source(&desc, 7, (1920, 1080), format).is_ok());
            assert!(validate_source(&desc, 0, (1280, 720), format).is_ok());
            for slice in [8, usize::MAX] {
                assert!(validate_source(&desc, slice, (1920, 1080), format).is_err());
            }
            for bad in [
                D3D11_TEXTURE2D_DESC {
                    Width: 1918,
                    ..desc
                },
                D3D11_TEXTURE2D_DESC {
                    Height: 1078,
                    ..desc
                },
                D3D11_TEXTURE2D_DESC {
                    MipLevels: 2,
                    ..desc
                },
                D3D11_TEXTURE2D_DESC {
                    ArraySize: 0,
                    ..desc
                },
                D3D11_TEXTURE2D_DESC {
                    Format: if dxgi == DXGI_FORMAT_NV12 {
                        DXGI_FORMAT_P010
                    } else {
                        DXGI_FORMAT_NV12
                    },
                    ..desc
                },
                D3D11_TEXTURE2D_DESC {
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 2,
                        Quality: 0,
                    },
                    ..desc
                },
            ] {
                assert!(validate_source(&bad, 0, (1920, 1080), format).is_err());
            }
        }
    }

    #[test]
    fn dxgi_luid_roundtrip_and_mismatch_guard() {
        use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_CREATE_DEVICE_FLAG, D3D11_SDK_VERSION, D3D11CreateDevice,
        };

        let Some(gpu) = crate::gpu::test_support::gpu_or_skip() else {
            return;
        };
        if !gpu.is_dx12() {
            return;
        }
        let dx12_luid = gpu
            .dx12_adapter_luid()
            .expect("DX12 context must report adapter LUID");
        if gpu.is_software_adapter() {
            assert!(!gpu.supports_zero_copy());
            assert_eq!(dxgi_adapter_index_for_luid(dx12_luid).unwrap(), None);
            assert_eq!(gpu.dxgi_adapter_index(), None);
            assert!(D3d11StagingPool::new(&gpu, &[(64, 64)], 1, &[GpuPixelFormat::Nv12]).is_err());
            return;
        }

        let index = dxgi_adapter_index_for_luid(dx12_luid)
            .expect("DXGI enumeration")
            .expect("hardware DXGI adapter matching DX12 LUID");
        assert_eq!(gpu.dxgi_adapter_index(), Some(index));
        assert_eq!(
            dxgi_adapter_index_for_luid(AdapterLuid::new(i32::MAX, u32::MAX))
                .expect("DXGI enumeration for bogus LUID"),
            None
        );

        // Create a D3D11 device on the matched DXGI adapter index and verify LUID parity.
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.expect("CreateDXGIFactory1");
        let adapter = unsafe { factory.EnumAdapters1(index) }.expect("EnumAdapters1(index)");
        let mut device = None;
        unsafe {
            D3D11CreateDevice(
                &adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                Default::default(),
                D3D11_CREATE_DEVICE_FLAG(0),
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                None,
            )
            .expect("D3D11CreateDevice on matched adapter");
        }
        let device = device.expect("D3D11 device");
        assert_eq!(
            d3d11_device_adapter_luid(&device).expect("D3D11 adapter LUID"),
            dx12_luid
        );

        // Defense-in-depth: staging pool rejects a D3D11 device whose LUID differs from DX12.
        let mut pool =
            D3d11StagingPool::new(&gpu, &[(64, 64)], 1, &[GpuPixelFormat::Nv12]).unwrap();
        pool.dx12_adapter_luid = AdapterLuid::new(
            dx12_luid.high.wrapping_add(1),
            dx12_luid.low.wrapping_add(1),
        );
        let err = pool
            .init_with_device(device)
            .expect_err("mismatched adapter LUID must fail before OpenSharedHandle");
        assert!(
            matches!(err, D3d11InteropError::Dxgi(ref msg) if msg.contains("does not match DX12 render adapter LUID")),
            "unexpected error: {err}"
        );
    }
}
