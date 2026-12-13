//! CPU RGBA -> NV12 conversion mirroring `shaders/rgba_to_nv12.wgsl`.

use super::color::YuvColor;
use thiserror::Error;

/// Errors from CPU NV12 conversion.
#[derive(Debug, Clone, Error)]
pub enum Nv12CpuError {
    /// NV12 requires even, nonzero dimensions with `stride >= width`.
    #[error("NV12 dimensions must be even, got {width}x{height}")]
    OddDimensions {
        /// Requested output width.
        width: u32,
        /// Requested output height.
        height: u32,
    },
    /// The RGBA buffer is too small for `stride * height * 4`.
    #[error("RGBA buffer too small: {actual} bytes, need {expected}")]
    ShortBuffer {
        /// Required byte length.
        expected: usize,
        /// Supplied byte length.
        actual: usize,
    },
}

/// NV12-legal dimensions for a viewport: width floored to a multiple of 4, height to 2.
pub const fn nv12_dims(width: u32, height: u32) -> (u32, u32) {
    (width & !3, height & !1)
}

/// Convert sRGB-domain RGBA bytes to BT.709 limited-range NV12.
pub fn rgba_to_nv12_into(
    rgba: &[u8],
    stride_px: u32,
    width: u32,
    height: u32,
    out: &mut Vec<u8>,
) -> Result<(), Nv12CpuError> {
    rgba_to_nv12_with_color_into(rgba, stride_px, width, height, YuvColor::default(), out)
}

/// Convert nonlinear RGBA bytes to 8-bit NV12 with the specified matrix and range.
pub fn rgba_to_nv12_with_color_into(
    rgba: &[u8],
    stride_px: u32,
    width: u32,
    height: u32,
    color: YuvColor,
    out: &mut Vec<u8>,
) -> Result<(), Nv12CpuError> {
    if width == 0
        || height == 0
        || !width.is_multiple_of(2)
        || !height.is_multiple_of(2)
        || stride_px < width
    {
        return Err(Nv12CpuError::OddDimensions { width, height });
    }
    let (stride, w, h) = (stride_px as usize, width as usize, height as usize);
    let expected = stride * h * 4;
    if rgba.len() < expected {
        return Err(Nv12CpuError::ShortBuffer {
            expected,
            actual: rgba.len(),
        });
    }
    let y_size = w * h;
    out.resize(y_size + y_size / 2, 0);
    let (y_plane, uv_plane) = out.split_at_mut(y_size);
    let px = |x: usize, y: usize| {
        let i = (y * stride + x) * 4;
        [
            rgba[i] as f32 / 255.0,
            rgba[i + 1] as f32 / 255.0,
            rgba[i + 2] as f32 / 255.0,
        ]
    };
    let ([kr, kg, kb], [cb_r, cb_g, _], [_, cr_g, cr_b]) =
        super::color::yuv_encode_coefficients(color);
    let (y_off, y_sc, c_sc) = super::color::yuv_encode_range(color);
    let q = |v: f32| (v + 0.5).clamp(0.0, 255.0) as u8;
    for row in 0..h {
        for col in 0..w {
            let [r, g, b] = px(col, row);
            y_plane[row * w + col] = q(y_off + y_sc * (kr * r + kg * g + kb * b));
        }
        if row.is_multiple_of(2) {
            for x in (0..w).step_by(2) {
                let (xp, xn) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let (t0, t1, t2) = (px(xp, row), px(x, row), px(xn, row));
                let (b0, b1, b2) = (px(xp, row + 1), px(x, row + 1), px(xn, row + 1));
                let [r, g, b] = std::array::from_fn(|k| {
                    ((t0[k] + 2.0 * t1[k] + t2[k]) + (b0[k] + 2.0 * b1[k] + b2[k])) * 0.125
                });
                let uv = (row / 2) * w + x;
                uv_plane[uv] = q(128.0 + c_sc * (cb_r * r + cb_g * g + 0.5 * b));
                uv_plane[uv + 1] = q(128.0 + c_sc * (0.5 * r + cr_g * g + cr_b * b));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convert(rgba: &[u8], stride: u32, w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::new();
        rgba_to_nv12_into(rgba, stride, w, h, &mut out).unwrap();
        out
    }

    #[test]
    fn cpu_nv12_conversion_cosited_chroma_stride_and_validation() {
        let solid = |r, g, b, w: usize, h: usize| [r, g, b, 255].repeat(w * h);
        let blk = convert(&solid(0, 0, 0, 4, 2), 4, 4, 2);
        let wht = convert(&solid(255, 255, 255, 4, 2), 4, 4, 2);
        let red = convert(&solid(255, 0, 0, 4, 2), 4, 4, 2);
        assert!(blk[..8].iter().all(|&y| y == 16) && blk[8..].iter().all(|&c| c == 128));
        assert!(wht[..8].iter().all(|&y| y == 235) && wht[8..].iter().all(|&c| c == 128));
        assert_eq!((red[0], red[8], red[9]), (63, 102, 240));
        let avg = convert(
            &[
                255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255,
            ],
            2,
            2,
            2,
        );
        assert_eq!((avg[4], avg[5]), (171, 179));

        let (mut even, mut odd) = (solid(0, 0, 0, 6, 2), solid(0, 0, 0, 6, 2));
        for r in 0..2 {
            even[(r * 6 + 2) * 4..][..4].copy_from_slice(&[255, 0, 0, 255]);
            odd[(r * 6 + 3) * 4..][..4].copy_from_slice(&[255, 0, 0, 255]);
        }
        let (e_uv, o_uv) = (
            &convert(&even, 6, 6, 2)[12..],
            &convert(&odd, 6, 6, 2)[12..],
        );
        assert_eq!(
            (
                e_uv[0], e_uv[3], e_uv[4], o_uv[0], o_uv[3], o_uv[5], o_uv[2]
            ),
            (128, 184, 128, 128, 156, 156, o_uv[4])
        );

        let mut strided = solid(100, 100, 100, 6, 2);
        for r in 0..2 {
            for c in 4..6 {
                strided[(r * 6 + c) * 4..][..4].copy_from_slice(&[255, 0, 255, 255]);
            }
        }
        assert_eq!(
            convert(&strided, 6, 4, 2),
            convert(&solid(100, 100, 100, 4, 2), 4, 4, 2)
        );
        let mut out = Vec::new();
        assert!(
            rgba_to_nv12_into(&solid(0, 0, 0, 3, 2), 3, 3, 2, &mut out).is_err()
                && rgba_to_nv12_into(&[0; 8], 4, 4, 2, &mut out).is_err()
        );
        assert_eq!(
            (
                nv12_dims(1920, 1080),
                nv12_dims(1923, 1081),
                nv12_dims(2, 3)
            ),
            ((1920, 1080), (1920, 1080), (0, 2))
        );
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn cpu_kernel_agrees_with_the_gpu_converter() {
        let Some(gpu) = crate::stitch::test_support::gpu_or_skip() else {
            return;
        };
        let (w, h, mut st) = (64u32, 32u32, 0x1234_5678u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            for c in px.iter_mut().take(3) {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *c = (st >> 24) as u8;
            }
            px[3] = 255;
        }
        let tex = crate::render::renderer::video_plane(
            gpu.device(),
            w,
            h,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        crate::render::renderer::write_video_plane(&gpu, &tex, &rgba, w * 4);
        for (color, _) in crate::render::color::tests::vectors() {
            let mut conv =
                crate::gpu::yuv_converter::YuvConverter::with_color(&gpu, w, h, color).unwrap();
            let empty = gpu
                .device()
                .create_command_encoder(&Default::default())
                .finish();
            assert!(
                conv.convert_and_readback(&gpu, &tex, empty, None)
                    .unwrap()
                    .is_none()
            );
            let gpu_nv12 = conv.flush_pending(&gpu).unwrap().unwrap().0.to_vec();
            let mut cpu_nv12 = Vec::new();
            rgba_to_nv12_with_color_into(&rgba, w, w, h, color, &mut cpu_nv12).unwrap();
            assert!(
                gpu_nv12.len() == cpu_nv12.len()
                    && gpu_nv12
                        .iter()
                        .zip(&cpu_nv12)
                        .all(|(&g, &c)| g.abs_diff(c) <= 1)
            );
        }
    }
}
