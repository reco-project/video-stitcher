//! VA-API `DRM_PRIME_2` DMA-BUF frame extraction and descriptor validation.

use reco_core::render::color::YuvSampleFormat;
use reco_core::source::{DmaBufFrame, DmaBufFrameInfo, DmaBufOrigin, DmaBufPlane, DmaBufTiling};
use reco_interop::dmabuf::DRM_FORMAT_MOD_INVALID;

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

struct OwnedAvFrame(*mut ffi::AVFrame);
// SAFETY: `OwnedAvFrame` exclusively owns a mapped DRM_PRIME `AVFrame` whose
// immutable descriptor and backing VA surface stay valid across threads until drop.
unsafe impl Send for OwnedAvFrame {}
unsafe impl Sync for OwnedAvFrame {}

impl Drop for OwnedAvFrame {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by `av_frame_alloc` and is owned solely here.
            unsafe { ffi::av_frame_free(&mut self.0) };
        }
    }
}

/// Export the current VA-API `AVFrame` as a `DRM_PRIME_2` DMA-BUF frame.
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
    // SAFETY: `drm.0` is freshly allocated and `decoded_frame` is a live VAAPI frame.
    let ret = unsafe {
        (*drm.0).format = ffi::AVPixelFormat::AV_PIX_FMT_DRM_PRIME as i32;
        let flags = (ffi::AV_HWFRAME_MAP_READ as u32 | ffi::AV_HWFRAME_MAP_DIRECT as u32)
            as std::ffi::c_int;
        ffi::av_hwframe_map(drm.0, decoded_frame.as_ptr(), flags)
    };
    if ret < 0 {
        return Err(DecodeError::ConversionError(format!(
            "av_hwframe_map(VAAPI -> DRM_PRIME) failed (error {ret})"
        )));
    }
    // SAFETY: On success `data[0]` points to an `AVDRMFrameDescriptor` owned by `drm.0`.
    let desc_ptr = unsafe { (*drm.0).data[0] as *const ffi::AVDRMFrameDescriptor };
    let desc = unsafe { desc_ptr.as_ref() }.ok_or_else(|| {
        DecodeError::ConversionError("mapped DRM_PRIME frame has null AVDRMFrameDescriptor".into())
    })?;
    let info =
        parse_drm_frame_descriptor(desc, width, height).map_err(DecodeError::ConversionError)?;
    // SAFETY: `drm` keeps the mapped `AVFrame` and PRIME fds alive until all clones drop.
    let frame = unsafe { DmaBufFrame::new(info, drm) };
    Ok(VaapiFrame {
        frame,
        timestamp_us,
    })
}

/// Validate and translate an `AVDRMFrameDescriptor` into a [`DmaBufFrameInfo`].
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
            "invalid DRM_PRIME object count {}",
            desc.nb_objects
        ));
    }
    if desc.nb_layers <= 0 || desc.nb_layers > max_planes {
        return Err(format!("invalid DRM_PRIME layer count {}", desc.nb_layers));
    }

    let (sample_format, y_desc, uv_desc) = match desc.nb_layers {
        2 => {
            let (l0, l1) = (&desc.layers[0], &desc.layers[1]);
            if l0.nb_planes != 1 || l1.nb_planes != 1 {
                return Err(format!(
                    "separate DRM_PRIME layers must have 1 plane each (no aux planes), got ({}, {})",
                    l0.nb_planes, l1.nb_planes
                ));
            }
            let fmt = match (l0.format, l1.format) {
                (DRM_FORMAT_R8, DRM_FORMAT_GR88) => YuvSampleFormat::Unorm8,
                (DRM_FORMAT_R16, DRM_FORMAT_GR1616) => YuvSampleFormat::P010,
                (f0, f1) => {
                    return Err(format!(
                        "unsupported separate DRM_PRIME layer formats: (0x{f0:08x}, 0x{f1:08x})"
                    ));
                }
            };
            (fmt, &l0.planes[0], &l1.planes[0])
        }
        1 => {
            let l0 = &desc.layers[0];
            if l0.nb_planes != 2 {
                return Err(format!(
                    "composed DRM_PRIME layer must have exactly 2 planes (no aux planes), got {}",
                    l0.nb_planes
                ));
            }
            let fmt = match l0.format {
                DRM_FORMAT_NV12 => YuvSampleFormat::Unorm8,
                DRM_FORMAT_P010 => YuvSampleFormat::P010,
                f0 => {
                    return Err(format!(
                        "unsupported composed DRM_PRIME layer format: 0x{f0:08x}"
                    ));
                }
            };
            (fmt, &l0.planes[0], &l0.planes[1])
        }
        n => return Err(format!("unsupported DRM_PRIME layer count {n}")),
    };

    let sample_bytes = match sample_format {
        YuvSampleFormat::Unorm8 => 1u64,
        YuvSampleFormat::P010 => 2u64,
    };
    let min_row = u64::from(width) * sample_bytes;
    let nb_objects = desc.nb_objects as usize;
    Ok(DmaBufFrameInfo {
        width,
        height,
        sample_format,
        y: parse_plane(desc, nb_objects, y_desc, min_row, u64::from(height), "Y")?,
        uv: parse_plane(
            desc,
            nb_objects,
            uv_desc,
            min_row,
            u64::from(height / 2),
            "UV",
        )?,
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
                "{label} plane object_index {} out of range",
                plane.object_index
            )
        })?;
    let obj = &desc.objects[obj_idx];
    if obj.fd < 0 {
        return Err(format!("{label} plane has invalid DMA-BUF fd {}", obj.fd));
    }
    if obj.format_modifier == DRM_FORMAT_MOD_INVALID {
        return Err(format!("{label} plane has DRM_FORMAT_MOD_INVALID"));
    }
    let offset = u64::try_from(plane.offset)
        .map_err(|_| format!("{label} plane has negative offset {}", plane.offset))?;
    let pitch = u64::try_from(plane.pitch)
        .ok()
        .filter(|&p| p >= min_row_bytes)
        .ok_or_else(|| format!("{label} plane pitch {} < {min_row_bytes}", plane.pitch))?;
    let object_size = obj.size as u64;
    let end = pitch
        .checked_mul(rows)
        .and_then(|b| offset.checked_add(b))
        .ok_or_else(|| format!("{label} plane extent overflow"))?;
    if object_size == 0 || end > object_size {
        return Err(format!(
            "{label} plane extent {end} exceeds object size {object_size}"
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_separate(w: isize, h: isize, bpp: isize, modifier: u64) -> ffi::AVDRMFrameDescriptor {
        let mut d: ffi::AVDRMFrameDescriptor = unsafe { std::mem::zeroed() };
        let pitch = w * bpp;
        d.nb_objects = 1;
        d.objects[0] = ffi::AVDRMObjectDescriptor {
            fd: 9,
            size: (pitch * h * 3 / 2) as usize,
            format_modifier: modifier,
        };
        d.nb_layers = 2;
        d.layers[0].format = if bpp == 1 {
            DRM_FORMAT_R8
        } else {
            DRM_FORMAT_R16
        };
        d.layers[0].nb_planes = 1;
        d.layers[0].planes[0] = ffi::AVDRMPlaneDescriptor {
            object_index: 0,
            offset: 0,
            pitch,
        };
        d.layers[1].format = if bpp == 1 {
            DRM_FORMAT_GR88
        } else {
            DRM_FORMAT_GR1616
        };
        d.layers[1].nb_planes = 1;
        d.layers[1].planes[0] = ffi::AVDRMPlaneDescriptor {
            object_index: 0,
            offset: pitch * h,
            pitch,
        };
        d
    }

    #[test]
    fn parses_separate_and_composed_nv12_p010_and_rejects_invalid() {
        let nv12 = parse_drm_frame_descriptor(&mk_separate(64, 48, 1, 0), 64, 48).unwrap();
        assert_eq!(nv12.sample_format, YuvSampleFormat::Unorm8);
        assert_eq!(nv12.origin, DmaBufOrigin::Vaapi);

        let p010 = parse_drm_frame_descriptor(&mk_separate(64, 48, 2, 0x102), 64, 48).unwrap();
        assert_eq!(p010.sample_format, YuvSampleFormat::P010);
        assert_eq!(p010.y.tiling, DmaBufTiling::DrmModifier(0x102));

        for (fourcc, expected, bpp) in [
            (DRM_FORMAT_NV12, YuvSampleFormat::Unorm8, 1isize),
            (DRM_FORMAT_P010, YuvSampleFormat::P010, 2isize),
        ] {
            let mut d: ffi::AVDRMFrameDescriptor = unsafe { std::mem::zeroed() };
            let pitch = 320 * bpp;
            d.nb_objects = 1;
            d.objects[0] = ffi::AVDRMObjectDescriptor {
                fd: 5,
                size: (pitch * 240 * 3 / 2) as usize,
                format_modifier: 0,
            };
            d.nb_layers = 1;
            d.layers[0].format = fourcc;
            d.layers[0].nb_planes = 2;
            d.layers[0].planes[0] = ffi::AVDRMPlaneDescriptor {
                object_index: 0,
                offset: 0,
                pitch,
            };
            d.layers[0].planes[1] = ffi::AVDRMPlaneDescriptor {
                object_index: 0,
                offset: pitch * 240,
                pitch,
            };
            assert_eq!(
                parse_drm_frame_descriptor(&d, 320, 240)
                    .unwrap()
                    .sample_format,
                expected
            );
        }

        type DrmMut = fn(&mut ffi::AVDRMFrameDescriptor);
        let base = mk_separate(64, 48, 1, 0);
        let mutations: [(&str, DrmMut); 6] = [
            ("DRM_FORMAT_MOD_INVALID", |d| {
                d.objects[0].format_modifier = DRM_FORMAT_MOD_INVALID
            }),
            ("aux planes", |d| d.layers[0].nb_planes = 2),
            ("object_index", |d| d.layers[1].planes[0].object_index = 1),
            ("pitch", |d| d.layers[0].planes[0].pitch = 32),
            ("exceeds object size", |d| d.objects[0].size -= 1),
            ("invalid DMA-BUF fd", |d| d.objects[0].fd = -1),
        ];
        for (needle, mutate) in mutations {
            let mut bad = base;
            mutate(&mut bad);
            let err = parse_drm_frame_descriptor(&bad, 64, 48).unwrap_err();
            assert!(err.contains(needle), "expected {needle:?} in {err:?}");
        }
    }
}
