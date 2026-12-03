//! VA-API `DRM_PRIME_2` DMA-BUF frame extraction and descriptor validation.

use reco_core::interop::dmabuf::DRM_FORMAT_MOD_INVALID;
use reco_core::render::color::YuvSampleFormat;
use reco_core::source::{DmaBufFrame, DmaBufFrameInfo, DmaBufOrigin, DmaBufPlane, DmaBufTiling};

use super::hw_frame::VaapiFrame;
use super::{DecodeError, ffmpeg};
use ffmpeg::ffi;
use ffmpeg::util::frame::video::Video as VideoFrame;

const fn drm_fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

const DRM_FORMAT_R8: u32 = drm_fourcc(b'R', b'8', b' ', b' ');
const DRM_FORMAT_R16: u32 = drm_fourcc(b'R', b'1', b'6', b' ');
const DRM_FORMAT_GR88: u32 = drm_fourcc(b'G', b'R', b'8', b'8');
const DRM_FORMAT_GR1616: u32 = drm_fourcc(b'G', b'R', b'3', b'2');
const DRM_FORMAT_NV12: u32 = drm_fourcc(b'N', b'V', b'1', b'2');
const DRM_FORMAT_P010: u32 = drm_fourcc(b'P', b'0', b'1', b'0');

/// Owns a mapped `AV_PIX_FMT_DRM_PRIME` `AVFrame` keeping the underlying VAAPI
/// surface and exported DMA-BUF file descriptors alive until GPU reads finish.
struct OwnedAvFrame(*mut ffi::AVFrame);

// SAFETY: `OwnedAvFrame` exclusively owns a mapped `AVFrame` produced by
// `av_frame_alloc` + `av_hwframe_map`. Its immutable DRM PRIME descriptor and
// backing VA surface remain valid across threads until `av_frame_free` runs.
unsafe impl Send for OwnedAvFrame {}
unsafe impl Sync for OwnedAvFrame {}

impl Drop for OwnedAvFrame {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by `av_frame_alloc` and is solely
            // owned by this wrapper.
            unsafe {
                ffi::av_frame_free(&mut self.0);
            }
        }
    }
}

/// Export the current VA-API `AVFrame` as a `DRM_PRIME_2` DMA-BUF frame.
///
/// `av_hwframe_map` synchronizes the VA surface (`vaSyncSurface`) before
/// returning, and pins a reference to `decoded_frame` inside the mapped DRM
/// frame until the returned [`VaapiFrame`] (and all clones) are dropped.
pub(super) fn extract_vaapi_frame(
    decoded_frame: &VideoFrame,
    width: u32,
    height: u32,
    timestamp_us: i64,
) -> Result<VaapiFrame, DecodeError> {
    // SAFETY: `av_frame_alloc` returns an empty owned AVFrame or null on OOM.
    let raw_drm = unsafe { ffi::av_frame_alloc() };
    if raw_drm.is_null() {
        return Err(DecodeError::Ffmpeg(
            "failed to allocate DRM_PRIME AVFrame".into(),
        ));
    }
    let drm = OwnedAvFrame(raw_drm);
    // SAFETY: `drm.0` is freshly allocated and exclusively owned here.
    unsafe {
        (*drm.0).format = ffi::AVPixelFormat::AV_PIX_FMT_DRM_PRIME as i32;
    }
    let flags = (ffi::AV_HWFRAME_MAP_READ as std::ffi::c_int)
        | (ffi::AV_HWFRAME_MAP_DIRECT as std::ffi::c_int);
    // SAFETY: `drm.0` is a blank DRM_PRIME destination frame and `decoded_frame`
    // is a live VAAPI frame managed by `VideoDecoder`.
    let ret = unsafe { ffi::av_hwframe_map(drm.0, decoded_frame.as_ptr(), flags) };
    if ret < 0 {
        return Err(DecodeError::ConversionError(format!(
            "av_hwframe_map(VAAPI -> DRM_PRIME) failed (error {ret})"
        )));
    }
    // SAFETY: On success `av_hwframe_map` stores `*const AVDRMFrameDescriptor`
    // in `data[0]`, owned by `drm.0` until `av_frame_free`.
    let desc_ptr = unsafe { (*drm.0).data[0] as *const ffi::AVDRMFrameDescriptor };
    if desc_ptr.is_null() {
        return Err(DecodeError::ConversionError(
            "mapped DRM_PRIME frame has null AVDRMFrameDescriptor".into(),
        ));
    }
    let desc = unsafe { &*desc_ptr };
    let info =
        parse_drm_frame_descriptor(desc, width, height).map_err(DecodeError::ConversionError)?;
    // SAFETY: `drm` keeps the mapped `AVFrame`, its VA surface reference, and
    // all exported PRIME file descriptors alive until the final `DmaBufFrame`
    // clone is dropped.
    let frame = unsafe { DmaBufFrame::new(info, drm) };
    Ok(VaapiFrame {
        frame,
        timestamp_us,
    })
}

/// Validate and translate an FFmpeg `AVDRMFrameDescriptor` into a unified
/// [`DmaBufFrameInfo`] for Vulkan DMA-BUF import.
///
/// Accepts both separate-layer (`R8` + `GR88`, `R16` + `GR1616`) and composed
/// single-layer (`NV12`, `P010`) descriptors, rejecting unknown modifiers
/// (`DRM_FORMAT_MOD_INVALID`), extra auxiliary planes (e.g. Intel CCS), and
/// invalid bounds or pitches.
pub(super) fn parse_drm_frame_descriptor(
    desc: &ffi::AVDRMFrameDescriptor,
    width: u32,
    height: u32,
) -> Result<DmaBufFrameInfo, String> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(format!(
            "VAAPI DRM_PRIME frame requires nonempty even dimensions, got {width}x{height}"
        ));
    }
    let max_planes = ffi::AV_DRM_MAX_PLANES as i32;
    if desc.nb_objects <= 0 || desc.nb_objects > max_planes {
        return Err(format!(
            "invalid DRM_PRIME object count {} (expected 1..={max_planes})",
            desc.nb_objects
        ));
    }
    if desc.nb_layers <= 0 || desc.nb_layers > max_planes {
        return Err(format!(
            "invalid DRM_PRIME layer count {} (expected 1..={max_planes})",
            desc.nb_layers
        ));
    }
    let nb_objects = desc.nb_objects as usize;

    let (sample_format, y_desc, uv_desc) = match desc.nb_layers {
        2 => {
            let l0 = &desc.layers[0];
            let l1 = &desc.layers[1];
            if l0.nb_planes != 1 || l1.nb_planes != 1 {
                return Err(format!(
                    "separate DRM_PRIME layers must have 1 plane each (no aux planes), got ({}, {})",
                    l0.nb_planes, l1.nb_planes
                ));
            }
            let sample_format = match (l0.format, l1.format) {
                (DRM_FORMAT_R8, DRM_FORMAT_GR88) => YuvSampleFormat::Unorm8,
                (DRM_FORMAT_R16, DRM_FORMAT_GR1616) => YuvSampleFormat::P010,
                (f0, f1) => {
                    return Err(format!(
                        "unsupported separate DRM_PRIME layer formats: ({}, {})",
                        format_fourcc(f0),
                        format_fourcc(f1)
                    ));
                }
            };
            (sample_format, &l0.planes[0], &l1.planes[0])
        }
        1 => {
            let l0 = &desc.layers[0];
            if l0.nb_planes != 2 {
                return Err(format!(
                    "composed DRM_PRIME layer must have exactly 2 planes (no aux planes), got {}",
                    l0.nb_planes
                ));
            }
            let sample_format = match l0.format {
                DRM_FORMAT_NV12 => YuvSampleFormat::Unorm8,
                DRM_FORMAT_P010 => YuvSampleFormat::P010,
                f0 => {
                    return Err(format!(
                        "unsupported composed DRM_PRIME layer format: {}",
                        format_fourcc(f0)
                    ));
                }
            };
            (sample_format, &l0.planes[0], &l0.planes[1])
        }
        layers => {
            return Err(format!(
                "unsupported DRM_PRIME layer count {layers} (expected 1 or 2)"
            ));
        }
    };

    let sample_bytes = match sample_format {
        YuvSampleFormat::Unorm8 => 1u64,
        YuvSampleFormat::P010 => 2u64,
    };
    let min_row_bytes = u64::from(width) * sample_bytes;
    let y = parse_plane(
        desc,
        nb_objects,
        y_desc,
        min_row_bytes,
        u64::from(height),
        "Y",
    )?;
    let uv = parse_plane(
        desc,
        nb_objects,
        uv_desc,
        min_row_bytes,
        u64::from(height / 2),
        "UV",
    )?;

    Ok(DmaBufFrameInfo {
        width,
        height,
        sample_format,
        y,
        uv,
        origin: DmaBufOrigin::Vaapi,
    })
}

fn parse_plane(
    desc: &ffi::AVDRMFrameDescriptor,
    nb_objects: usize,
    plane: &ffi::AVDRMPlaneDescriptor,
    min_row_bytes: u64,
    rows: u64,
    label: &str,
) -> Result<DmaBufPlane, String> {
    let obj_idx = usize::try_from(plane.object_index)
        .ok()
        .filter(|&i| i < nb_objects)
        .ok_or_else(|| {
            format!(
                "{label} plane object_index {} out of range (nb_objects={nb_objects})",
                plane.object_index
            )
        })?;
    let obj = &desc.objects[obj_idx];
    if obj.fd < 0 {
        return Err(format!("{label} plane has invalid DMA-BUF fd {}", obj.fd));
    }
    if obj.format_modifier == DRM_FORMAT_MOD_INVALID {
        return Err(format!(
            "{label} plane has unknown modifier DRM_FORMAT_MOD_INVALID"
        ));
    }
    let offset = u64::try_from(plane.offset)
        .map_err(|_| format!("{label} plane has negative offset {}", plane.offset))?;
    let pitch = u64::try_from(plane.pitch)
        .ok()
        .filter(|&p| p >= min_row_bytes)
        .ok_or_else(|| {
            format!(
                "{label} plane pitch {} is smaller than minimum row width {min_row_bytes}",
                plane.pitch
            )
        })?;
    let object_size = obj.size as u64;
    let plane_end = pitch
        .checked_mul(rows)
        .and_then(|bytes| offset.checked_add(bytes))
        .ok_or_else(|| format!("{label} plane byte extent overflow"))?;
    if object_size == 0 || plane_end > object_size {
        return Err(format!(
            "{label} plane extent ({offset} + {pitch} * {rows} = {plane_end}) exceeds object size {object_size}"
        ));
    }
    Ok(DmaBufPlane {
        fd: obj.fd,
        offset,
        pitch,
        object_size,
        tiling: DmaBufTiling::DrmModifier(obj.format_modifier),
    })
}

fn format_fourcc(fourcc: u32) -> String {
    let bytes = fourcc.to_le_bytes();
    if bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        format!(
            "'{}' (0x{fourcc:08x})",
            std::str::from_utf8(&bytes).unwrap_or("????")
        )
    } else {
        format!("0x{fourcc:08x}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_desc() -> ffi::AVDRMFrameDescriptor {
        // SAFETY: `AVDRMFrameDescriptor` is a plain C POD struct.
        unsafe { std::mem::zeroed() }
    }

    #[test]
    fn parses_separate_layer_nv12_and_p010() {
        let mut nv12 = zero_desc();
        nv12.nb_objects = 1;
        nv12.objects[0] = ffi::AVDRMObjectDescriptor {
            fd: 11,
            size: 1920 * 1080 * 3 / 2 + 4096,
            format_modifier: 0,
        };
        nv12.nb_layers = 2;
        nv12.layers[0].format = DRM_FORMAT_R8;
        nv12.layers[0].nb_planes = 1;
        nv12.layers[0].planes[0] = ffi::AVDRMPlaneDescriptor {
            object_index: 0,
            offset: 0,
            pitch: 1920,
        };
        nv12.layers[1].format = DRM_FORMAT_GR88;
        nv12.layers[1].nb_planes = 1;
        nv12.layers[1].planes[0] = ffi::AVDRMPlaneDescriptor {
            object_index: 0,
            offset: 1920 * 1080,
            pitch: 1920,
        };
        let info = parse_drm_frame_descriptor(&nv12, 1920, 1080).unwrap();
        assert_eq!(info.sample_format, YuvSampleFormat::Unorm8);
        assert_eq!(info.y.fd, 11);
        assert_eq!(info.y.tiling, DmaBufTiling::DrmModifier(0));
        assert_eq!(info.uv.offset, 1920 * 1080);
        assert_eq!(info.origin, DmaBufOrigin::Vaapi);

        let mut p010 = zero_desc();
        p010.nb_objects = 2;
        p010.objects[0] = ffi::AVDRMObjectDescriptor {
            fd: 21,
            size: 640 * 2 * 360,
            format_modifier: 0x0100_0000_0000_0002,
        };
        p010.objects[1] = ffi::AVDRMObjectDescriptor {
            fd: 22,
            size: 640 * 2 * 180,
            format_modifier: 0x0100_0000_0000_0002,
        };
        p010.nb_layers = 2;
        p010.layers[0].format = DRM_FORMAT_R16;
        p010.layers[0].nb_planes = 1;
        p010.layers[0].planes[0] = ffi::AVDRMPlaneDescriptor {
            object_index: 0,
            offset: 0,
            pitch: 1280,
        };
        p010.layers[1].format = DRM_FORMAT_GR1616;
        p010.layers[1].nb_planes = 1;
        p010.layers[1].planes[0] = ffi::AVDRMPlaneDescriptor {
            object_index: 1,
            offset: 0,
            pitch: 1280,
        };
        let info = parse_drm_frame_descriptor(&p010, 640, 360).unwrap();
        assert_eq!(info.sample_format, YuvSampleFormat::P010);
        assert_eq!(info.y.fd, 21);
        assert_eq!(info.uv.fd, 22);
        assert_eq!(
            info.y.tiling,
            DmaBufTiling::DrmModifier(0x0100_0000_0000_0002)
        );
    }

    #[test]
    fn parses_composed_single_layer_nv12_and_p010() {
        for (fourcc, expected_fmt, bpp) in [
            (DRM_FORMAT_NV12, YuvSampleFormat::Unorm8, 1isize),
            (DRM_FORMAT_P010, YuvSampleFormat::P010, 2isize),
        ] {
            let mut desc = zero_desc();
            let pitch = 320 * bpp;
            desc.nb_objects = 1;
            desc.objects[0] = ffi::AVDRMObjectDescriptor {
                fd: 5,
                size: (pitch * 240 * 3 / 2) as usize,
                format_modifier: 0,
            };
            desc.nb_layers = 1;
            desc.layers[0].format = fourcc;
            desc.layers[0].nb_planes = 2;
            desc.layers[0].planes[0] = ffi::AVDRMPlaneDescriptor {
                object_index: 0,
                offset: 0,
                pitch,
            };
            desc.layers[0].planes[1] = ffi::AVDRMPlaneDescriptor {
                object_index: 0,
                offset: pitch * 240,
                pitch,
            };
            let info = parse_drm_frame_descriptor(&desc, 320, 240).unwrap();
            assert_eq!(info.sample_format, expected_fmt);
            assert_eq!(info.uv.offset, (pitch * 240) as u64);
        }
    }

    #[test]
    fn rejects_invalid_modifier_aux_planes_and_bad_bounds() {
        let mut base = zero_desc();
        base.nb_objects = 1;
        base.objects[0] = ffi::AVDRMObjectDescriptor {
            fd: 9,
            size: 64 * 48 * 3 / 2,
            format_modifier: 0,
        };
        base.nb_layers = 2;
        base.layers[0].format = DRM_FORMAT_R8;
        base.layers[0].nb_planes = 1;
        base.layers[0].planes[0] = ffi::AVDRMPlaneDescriptor {
            object_index: 0,
            offset: 0,
            pitch: 64,
        };
        base.layers[1].format = DRM_FORMAT_GR88;
        base.layers[1].nb_planes = 1;
        base.layers[1].planes[0] = ffi::AVDRMPlaneDescriptor {
            object_index: 0,
            offset: 64 * 48,
            pitch: 64,
        };
        assert!(parse_drm_frame_descriptor(&base, 64, 48).is_ok());

        // DRM_FORMAT_MOD_INVALID
        let mut invalid_mod = base;
        invalid_mod.objects[0].format_modifier = DRM_FORMAT_MOD_INVALID;
        assert!(
            parse_drm_frame_descriptor(&invalid_mod, 64, 48)
                .unwrap_err()
                .contains("DRM_FORMAT_MOD_INVALID")
        );

        // Extra CCS aux plane in separate layer
        let mut aux_separate = base;
        aux_separate.layers[0].nb_planes = 2;
        assert!(
            parse_drm_frame_descriptor(&aux_separate, 64, 48)
                .unwrap_err()
                .contains("aux planes")
        );

        // Out-of-range object_index
        let mut bad_obj = base;
        bad_obj.layers[1].planes[0].object_index = 1;
        assert!(
            parse_drm_frame_descriptor(&bad_obj, 64, 48)
                .unwrap_err()
                .contains("object_index")
        );

        // Pitch smaller than row width
        let mut short_pitch = base;
        short_pitch.layers[0].planes[0].pitch = 32;
        assert!(
            parse_drm_frame_descriptor(&short_pitch, 64, 48)
                .unwrap_err()
                .contains("pitch")
        );

        // Extent exceeds object size
        let mut small_obj = base;
        small_obj.objects[0].size -= 1;
        assert!(
            parse_drm_frame_descriptor(&small_obj, 64, 48)
                .unwrap_err()
                .contains("exceeds object size")
        );

        // Negative fd
        let mut neg_fd = base;
        neg_fd.objects[0].fd = -1;
        assert!(
            parse_drm_frame_descriptor(&neg_fd, 64, 48)
                .unwrap_err()
                .contains("invalid DMA-BUF fd")
        );
    }
}
