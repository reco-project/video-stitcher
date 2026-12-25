//! CPU RGBA/RGB -> NV12 & YUV420P conversion mirroring `shaders/rgba_to_nv12.wgsl`.

use super::color::YuvColor;
use thiserror::Error;

/// Minimum output pixels before parallelizing standalone `rgba_to_nv12_with_color_into`.
const PARALLEL_PIXEL_THRESHOLD: usize = 65_536;

/// Row stripe height for parallel conversion (must be even for 4:2:0 chroma pairs).
const STRIPE_ROWS: usize = 32;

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

/// Pre-folded Q16 integer matrix coefficients for fast 8-bit RGB -> 8-bit YUV420 packing.
#[derive(Clone, Copy)]
struct FoldedYuvEncode {
    y_off: i32,
    yr: i32,
    yg: i32,
    yb: i32,
    /// Chroma coefficients pre-divided by `8 * 255` in Q16 for the 6-tap `[1,2,1] x [1,1]` sum.
    cb_r8: i32,
    cb_g8: i32,
    cb_b8: i32,
    cr_r8: i32,
    cr_g8: i32,
    cr_b8: i32,
}

impl FoldedYuvEncode {
    #[inline]
    fn new(color: YuvColor) -> Self {
        let ([kr, kg, kb], [cb_r, cb_g, cb_b], [cr_r, cr_g, cr_b]) =
            super::color::yuv_encode_coefficients(color);
        let (y_off, y_sc, c_sc) = super::color::yuv_encode_range(color);
        let q16 = 65536.0_f64;
        let y_k = f64::from(y_sc) / 255.0 * q16;
        let c_k = f64::from(c_sc) / (8.0 * 255.0) * q16;
        Self {
            y_off: ((f64::from(y_off) + 0.5) * q16).round() as i32,
            yr: (f64::from(kr) * y_k).round() as i32,
            yg: (f64::from(kg) * y_k).round() as i32,
            yb: (f64::from(kb) * y_k).round() as i32,
            cb_r8: (f64::from(cb_r) * c_k).round() as i32,
            cb_g8: (f64::from(cb_g) * c_k).round() as i32,
            cb_b8: (f64::from(cb_b) * c_k).round() as i32,
            cr_r8: (f64::from(cr_r) * c_k).round() as i32,
            cr_g8: (f64::from(cr_g) * c_k).round() as i32,
            cr_b8: (f64::from(cr_b) * c_k).round() as i32,
        }
    }

    #[inline]
    fn y_byte(self, r: u8, g: u8, b: u8) -> u8 {
        let y =
            (self.y_off + self.yr * i32::from(r) + self.yg * i32::from(g) + self.yb * i32::from(b))
                >> 16;
        y.clamp(0, 255) as u8
    }

    #[inline]
    fn uv_bytes_from_sum8(self, sr: u32, sg: u32, sb: u32) -> (u8, u8) {
        const CHROMA_MID_Q16: i32 = (128 * 65536) + 32768;
        let (ir, ig, ib) = (sr as i32, sg as i32, sb as i32);
        let u = ((CHROMA_MID_Q16 + self.cb_r8 * ir + self.cb_g8 * ig + self.cb_b8 * ib) >> 16)
            .clamp(0, 255) as u8;
        let v = ((CHROMA_MID_Q16 + self.cr_r8 * ir + self.cr_g8 * ig + self.cr_b8 * ib) >> 16)
            .clamp(0, 255) as u8;
        (u, v)
    }
}

#[inline]
fn convert_rgba_stripe_to_nv12(
    rgba: &[u8],
    stride_px: usize,
    width: usize,
    rows: usize,
    enc: FoldedYuvEncode,
    y_plane: &mut [u8],
    uv_plane: &mut [u8],
) {
    debug_assert!(width >= 2 && width.is_multiple_of(2) && rows.is_multiple_of(2));
    let stride_bytes = stride_px * 4;
    for pair in 0..(rows / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let src0 = &rgba[r0 * stride_bytes..r0 * stride_bytes + width * 4];
        let src1 = &rgba[r1 * stride_bytes..r1 * stride_bytes + width * 4];
        let (y0, y1) = y_plane[r0 * width..(r1 + 1) * width].split_at_mut(width);
        let uv = &mut uv_plane[pair * width..(pair + 1) * width];

        // Luma for both rows (auto-vectorizes cleanly).
        for col in 0..width {
            let i = col * 4;
            y0[col] = enc.y_byte(src0[i], src0[i + 1], src0[i + 2]);
            y1[col] = enc.y_byte(src1[i], src1[i + 1], src1[i + 2]);
        }

        // Cosited-left 6-tap chroma `[1, 2, 1]/4 x [1, 1]/2`.
        // Left edge (x = 0, xp clamped to 0):
        {
            let sr = 3 * (u32::from(src0[0]) + u32::from(src1[0]))
                + u32::from(src0[4])
                + u32::from(src1[4]);
            let sg = 3 * (u32::from(src0[1]) + u32::from(src1[1]))
                + u32::from(src0[5])
                + u32::from(src1[5]);
            let sb = 3 * (u32::from(src0[2]) + u32::from(src1[2]))
                + u32::from(src0[6])
                + u32::from(src1[6]);
            let (cu, cv) = enc.uv_bytes_from_sum8(sr, sg, sb);
            uv[0] = cu;
            uv[1] = cv;
        }
        // Interior even columns (x in 2..width, step 2; x+1 < width guaranteed since width is even).
        for x in (2..width).step_by(2) {
            let ip = (x - 1) * 4;
            let ic = x * 4;
            let in_ = (x + 1) * 4;
            let sr = u32::from(src0[ip])
                + 2 * u32::from(src0[ic])
                + u32::from(src0[in_])
                + u32::from(src1[ip])
                + 2 * u32::from(src1[ic])
                + u32::from(src1[in_]);
            let sg = u32::from(src0[ip + 1])
                + 2 * u32::from(src0[ic + 1])
                + u32::from(src0[in_ + 1])
                + u32::from(src1[ip + 1])
                + 2 * u32::from(src1[ic + 1])
                + u32::from(src1[in_ + 1]);
            let sb = u32::from(src0[ip + 2])
                + 2 * u32::from(src0[ic + 2])
                + u32::from(src0[in_ + 2])
                + u32::from(src1[ip + 2])
                + 2 * u32::from(src1[ic + 2])
                + u32::from(src1[in_ + 2]);
            let (cu, cv) = enc.uv_bytes_from_sum8(sr, sg, sb);
            uv[x] = cu;
            uv[x + 1] = cv;
        }
    }
}

/// Pack a tightly packed RGB24 stripe (`width * rows * 3` bytes, even `width` & `rows`) into strided NV12.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_rgb_stripe_to_nv12(
    rgb: &[u8],
    width: usize,
    rows: usize,
    color: YuvColor,
    y_plane: &mut [u8],
    y_stride: usize,
    uv_plane: &mut [u8],
    uv_stride: usize,
) {
    debug_assert!(width >= 2 && width.is_multiple_of(2) && rows.is_multiple_of(2));
    let enc = FoldedYuvEncode::new(color);
    let row_bytes = width * 3;
    for pair in 0..(rows / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let src0 = &rgb[r0 * row_bytes..(r0 + 1) * row_bytes];
        let src1 = &rgb[r1 * row_bytes..(r1 + 1) * row_bytes];
        let (head, tail) = y_plane[r0 * y_stride..].split_at_mut(y_stride);
        let (y0, y1) = (&mut head[..width], &mut tail[..width]);
        let uv_off = pair * uv_stride;
        let uv = &mut uv_plane[uv_off..uv_off + width];

        for col in 0..width {
            let i = col * 3;
            y0[col] = enc.y_byte(src0[i], src0[i + 1], src0[i + 2]);
            y1[col] = enc.y_byte(src1[i], src1[i + 1], src1[i + 2]);
        }

        {
            let sr = 3 * (u32::from(src0[0]) + u32::from(src1[0]))
                + u32::from(src0[3])
                + u32::from(src1[3]);
            let sg = 3 * (u32::from(src0[1]) + u32::from(src1[1]))
                + u32::from(src0[4])
                + u32::from(src1[4]);
            let sb = 3 * (u32::from(src0[2]) + u32::from(src1[2]))
                + u32::from(src0[5])
                + u32::from(src1[5]);
            let (cu, cv) = enc.uv_bytes_from_sum8(sr, sg, sb);
            uv[0] = cu;
            uv[1] = cv;
        }
        for x in (2..width).step_by(2) {
            let ip = (x - 1) * 3;
            let ic = x * 3;
            let in_ = (x + 1) * 3;
            let sr = u32::from(src0[ip])
                + 2 * u32::from(src0[ic])
                + u32::from(src0[in_])
                + u32::from(src1[ip])
                + 2 * u32::from(src1[ic])
                + u32::from(src1[in_]);
            let sg = u32::from(src0[ip + 1])
                + 2 * u32::from(src0[ic + 1])
                + u32::from(src0[in_ + 1])
                + u32::from(src1[ip + 1])
                + 2 * u32::from(src1[ic + 1])
                + u32::from(src1[in_ + 1]);
            let sb = u32::from(src0[ip + 2])
                + 2 * u32::from(src0[ic + 2])
                + u32::from(src0[in_ + 2])
                + u32::from(src1[ip + 2])
                + 2 * u32::from(src1[ic + 2])
                + u32::from(src1[in_ + 2]);
            let (cu, cv) = enc.uv_bytes_from_sum8(sr, sg, sb);
            uv[x] = cu;
            uv[x + 1] = cv;
        }
    }
}

/// Pack a tightly packed RGB24 stripe (`width * rows * 3` bytes, even `width` & `rows`) into strided planar YUV420P.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_rgb_stripe_to_yuv420p(
    rgb: &[u8],
    width: usize,
    rows: usize,
    color: YuvColor,
    y_plane: &mut [u8],
    y_stride: usize,
    u_plane: &mut [u8],
    u_stride: usize,
    v_plane: &mut [u8],
    v_stride: usize,
) {
    debug_assert!(width >= 2 && width.is_multiple_of(2) && rows.is_multiple_of(2));
    let enc = FoldedYuvEncode::new(color);
    let row_bytes = width * 3;
    let cw = width / 2;
    for pair in 0..(rows / 2) {
        let r0 = pair * 2;
        let r1 = r0 + 1;
        let src0 = &rgb[r0 * row_bytes..(r0 + 1) * row_bytes];
        let src1 = &rgb[r1 * row_bytes..(r1 + 1) * row_bytes];
        let (head, tail) = y_plane[r0 * y_stride..].split_at_mut(y_stride);
        let (y0, y1) = (&mut head[..width], &mut tail[..width]);
        let u_off = pair * u_stride;
        let v_off = pair * v_stride;
        let u_row = &mut u_plane[u_off..u_off + cw];
        let v_row = &mut v_plane[v_off..v_off + cw];

        for col in 0..width {
            let i = col * 3;
            y0[col] = enc.y_byte(src0[i], src0[i + 1], src0[i + 2]);
            y1[col] = enc.y_byte(src1[i], src1[i + 1], src1[i + 2]);
        }

        {
            let sr = 3 * (u32::from(src0[0]) + u32::from(src1[0]))
                + u32::from(src0[3])
                + u32::from(src1[3]);
            let sg = 3 * (u32::from(src0[1]) + u32::from(src1[1]))
                + u32::from(src0[4])
                + u32::from(src1[4]);
            let sb = 3 * (u32::from(src0[2]) + u32::from(src1[2]))
                + u32::from(src0[5])
                + u32::from(src1[5]);
            let (cu, cv) = enc.uv_bytes_from_sum8(sr, sg, sb);
            u_row[0] = cu;
            v_row[0] = cv;
        }
        for c in 1..cw {
            let x = c * 2;
            let ip = (x - 1) * 3;
            let ic = x * 3;
            let in_ = (x + 1) * 3;
            let sr = u32::from(src0[ip])
                + 2 * u32::from(src0[ic])
                + u32::from(src0[in_])
                + u32::from(src1[ip])
                + 2 * u32::from(src1[ic])
                + u32::from(src1[in_]);
            let sg = u32::from(src0[ip + 1])
                + 2 * u32::from(src0[ic + 1])
                + u32::from(src0[in_ + 1])
                + u32::from(src1[ip + 1])
                + 2 * u32::from(src1[ic + 1])
                + u32::from(src1[in_ + 1]);
            let sb = u32::from(src0[ip + 2])
                + 2 * u32::from(src0[ic + 2])
                + u32::from(src0[in_ + 2])
                + u32::from(src1[ip + 2])
                + 2 * u32::from(src1[ic + 2])
                + u32::from(src1[in_ + 2]);
            let (cu, cv) = enc.uv_bytes_from_sum8(sr, sg, sb);
            u_row[c] = cu;
            v_row[c] = cv;
        }
    }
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
    let enc = FoldedYuvEncode::new(color);

    let workers = if y_size >= PARALLEL_PIXEL_THRESHOLD {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(h.div_ceil(STRIPE_ROWS))
    } else {
        1
    };

    if workers <= 1 {
        convert_rgba_stripe_to_nv12(rgba, stride, w, h, enc, y_plane, uv_plane);
        return Ok(());
    }

    let y_chunks = y_plane.chunks_mut(STRIPE_ROWS * w);
    let uv_chunks = uv_plane.chunks_mut((STRIPE_ROWS / 2) * w);
    let stripes = std::sync::Mutex::new(y_chunks.zip(uv_chunks).enumerate());
    let run_worker = || loop {
        let next = {
            let mut guard = stripes.lock().unwrap_or_else(|e| e.into_inner());
            guard.next()
        };
        let Some((idx, (y_band, uv_band))) = next else {
            break;
        };
        let start_row = idx * STRIPE_ROWS;
        let rows = y_band.len() / w;
        let src = &rgba[start_row * stride * 4..(start_row + rows) * stride * 4];
        convert_rgba_stripe_to_nv12(src, stride, w, rows, enc, y_band, uv_band);
    };
    std::thread::scope(|scope| {
        for _ in 0..workers.saturating_sub(1) {
            if std::thread::Builder::new()
                .spawn_scoped(scope, run_worker)
                .is_err()
            {
                break;
            }
        }
        run_worker();
    });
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
    fn parallel_rgba_to_nv12_and_planar_pack_match_scalar() {
        let (w, h, mut st) = (320usize, 256usize, 0xCAFE_BABEu32);
        let mut rgba = vec![0u8; w * h * 4];
        let mut rgb = vec![0u8; w * h * 3];
        for i in 0..(w * h) {
            for c in 0..3 {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let b = (st >> 24) as u8;
                rgba[i * 4 + c] = b;
                rgb[i * 3 + c] = b;
            }
            rgba[i * 4 + 3] = 255;
        }
        let mut par = Vec::new();
        rgba_to_nv12_with_color_into(
            &rgba,
            w as u32,
            w as u32,
            h as u32,
            YuvColor::default(),
            &mut par,
        )
        .unwrap();
        let mut seq = vec![0u8; w * h * 3 / 2];
        let (sy, suv) = seq.split_at_mut(w * h);
        convert_rgba_stripe_to_nv12(
            &rgba,
            w,
            w,
            h,
            FoldedYuvEncode::new(YuvColor::default()),
            sy,
            suv,
        );
        assert_eq!(par, seq);

        let mut nv_from_rgb = vec![0u8; w * h * 3 / 2];
        let (ry, ruv) = nv_from_rgb.split_at_mut(w * h);
        pack_rgb_stripe_to_nv12(&rgb, w, h, YuvColor::default(), ry, w, ruv, w);
        assert_eq!(nv_from_rgb, seq);

        // Strided NV12 without trailing padding after the final row matches packed pixels
        // and leaves padding bytes untouched.
        let (ys, uvs) = (w + 13, w + 7);
        let mut sy_pad = vec![0xA5u8; (h - 1) * ys + w];
        let mut suv_pad = vec![0x5Au8; (h / 2 - 1) * uvs + w];
        pack_rgb_stripe_to_nv12(
            &rgb,
            w,
            h,
            YuvColor::default(),
            &mut sy_pad,
            ys,
            &mut suv_pad,
            uvs,
        );
        for r in 0..h {
            assert_eq!(&sy_pad[r * ys..r * ys + w], &seq[r * w..(r + 1) * w]);
            if r + 1 < h {
                assert!(sy_pad[r * ys + w..(r + 1) * ys].iter().all(|&b| b == 0xA5));
            }
        }
        for r in 0..(h / 2) {
            assert_eq!(
                &suv_pad[r * uvs..r * uvs + w],
                &seq[w * h + r * w..w * h + (r + 1) * w]
            );
            if r + 1 < h / 2 {
                assert!(
                    suv_pad[r * uvs + w..(r + 1) * uvs]
                        .iter()
                        .all(|&b| b == 0x5A)
                );
            }
        }

        let mut y_p = vec![0u8; w * h];
        let mut u_p = vec![0u8; w * h / 4];
        let mut v_p = vec![0u8; w * h / 4];
        pack_rgb_stripe_to_yuv420p(
            &rgb,
            w,
            h,
            YuvColor::default(),
            &mut y_p,
            w,
            &mut u_p,
            w / 2,
            &mut v_p,
            w / 2,
        );
        assert_eq!(y_p, &seq[..w * h]);
        for i in 0..(w * h / 4) {
            assert_eq!(u_p[i], seq[w * h + i * 2]);
            assert_eq!(v_p[i], seq[w * h + i * 2 + 1]);
        }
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
