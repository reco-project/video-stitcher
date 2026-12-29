//! Fuzz target: tensor views, CoreML stride validation, and strided YUV preprocessing.

#![no_main]

use std::collections::HashSet;

use libfuzzer_sys::fuzz_target;
use reco_core::detect::detector::{
    Nv12Planes, Yuv420pPlanes, YuvColor, YuvMatrix, YuvPlanes, YuvView,
};
use reco_core::detect::inference::{
    OwnedTensor, OwnedTensorData, SessionOutputs, TensorData, TensorView,
};
use reco_detect::preprocess::{CpuPreprocessor, NormalizeMode, ResizeMode};

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn u8(&mut self) -> u8 {
        if let Some((&b, rest)) = self.0.split_first() {
            self.0 = rest;
            b
        } else {
            0
        }
    }

    fn i64(&mut self) -> i64 {
        let mut buf = [0u8; 8];
        for slot in &mut buf {
            *slot = self.u8();
        }
        i64::from_le_bytes(buf)
    }

    fn slice(&mut self, max_len: usize) -> &'a [u8] {
        let n = self.0.len().min(max_len);
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        head
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > 16 * 1024 {
        return;
    }
    let mut c = Cursor(data);
    match c.u8() % 3 {
        0 => {
            // CoreML arbitrary-rank stride validator + brute-force injectivity check.
            let rank = (c.u8() % 6) as usize;
            let mut shape = Vec::with_capacity(rank);
            let mut strides = Vec::with_capacity(rank);
            for _ in 0..rank {
                let raw = c.u8();
                let d = match raw {
                    0..=200 => i64::from(raw % 8),
                    201..=220 => -i64::from(raw - 200),
                    221..=240 => i64::MAX,
                    _ => c.i64(),
                };
                shape.push(d);
            }
            for _ in 0..rank {
                let raw = c.u8();
                let s = match raw {
                    0..=200 => i64::from(raw % 32),
                    201..=220 => -i64::from(raw - 200),
                    221..=240 => i64::MAX,
                    _ => c.i64(),
                };
                strides.push(s);
            }
            let count = if (c.u8() & 1) == 0 {
                shape
                    .iter()
                    .try_fold(1i64, |acc, &d| acc.checked_mul(d))
                    .unwrap_or(c.i64())
            } else {
                c.i64()
            };
            if let Ok((dims, st, logical, required, contiguous)) =
                reco_detect::__fuzz_validate_coreml_tensor_layout(&shape, &strides, count)
            {
                assert_eq!(dims.len(), rank);
                assert_eq!(st.len(), rank);
                if logical > 0 && logical <= 256 {
                    let mut seen = HashSet::with_capacity(logical);
                    let mut coords = vec![0usize; rank];
                    for linear in 0..logical {
                        let mut offset = 0usize;
                        for ax in 0..rank {
                            offset = offset
                                .checked_add(coords[ax] * st[ax])
                                .expect("validated layout must never overflow offset");
                        }
                        assert!(
                            offset < required,
                            "offset {offset} >= required {required} for dims={dims:?} strides={st:?}"
                        );
                        assert!(
                            seen.insert(offset),
                            "overlapping offset {offset} for dims={dims:?} strides={st:?}"
                        );
                        if contiguous {
                            assert_eq!(offset, linear);
                        }
                        for ax in (0..rank).rev() {
                            coords[ax] += 1;
                            if coords[ax] < dims[ax] {
                                break;
                            }
                            coords[ax] = 0;
                        }
                    }
                }
            }
        }
        1 => {
            // TensorView / OwnedTensor / SessionOutputs validation.
            let rank = (c.u8() % 5) as usize;
            let shape: Vec<usize> = (0..rank)
                .map(|_| match c.u8() {
                    0..=220 => (c.u8() % 16) as usize,
                    221..=240 => usize::MAX / 2,
                    _ => 0,
                })
                .collect();
            let raw = c.slice(256);
            if let Ok(view) = TensorView::new(&shape, TensorData::U8(raw)) {
                let owned = view.to_owned_tensor();
                assert_eq!(owned.shape(), view.shape());
                let dup = SessionOutputs::new(vec![("a", owned.as_view()), ("a", owned.as_view())]);
                assert!(dup.is_err());
                let ok = SessionOutputs::new(vec![("a", owned.as_view())]).unwrap();
                assert_eq!(ok.len(), 1);
            }
            let _ = OwnedTensor::new(shape, OwnedTensorData::U8(raw.to_vec()));
        }
        _ => {
            // Strided YuvView + CpuPreprocessor.
            let w = u32::from(c.u8() % 33);
            let h = u32::from(c.u8() % 33);
            let dw = u32::from(c.u8() % 32 + 1);
            let dh = u32::from(c.u8() % 32 + 1);
            let matrix = match c.u8() % 3 {
                0 => YuvMatrix::Bt601,
                1 => YuvMatrix::Bt709,
                _ => YuvMatrix::Bt2020Ncl,
            };
            let color = YuvColor {
                matrix,
                full_range: (c.u8() & 1) != 0,
                ..YuvColor::default()
            };
            let resize = if (c.u8() & 1) == 0 {
                ResizeMode::Letterbox { pad_value: c.u8() }
            } else {
                ResizeMode::Stretch
            };
            let norm = match c.u8() % 3 {
                0 => NormalizeMode::Scale01,
                1 => NormalizeMode::ImageNet,
                _ => NormalizeMode::Raw255,
            };
            let Ok(mut prep) = CpuPreprocessor::new((dw, dh), resize, norm) else {
                return;
            };
            let kind = c.u8() % 3;
            let frame_bytes = c.slice(4096);
            match kind {
                0 => {
                    let y_stride = usize::from(c.u8() % 48);
                    let uv_stride = usize::from(c.u8() % 48);
                    let split = usize::from(c.u8()) * 8;
                    let split = split.min(frame_bytes.len());
                    let (y, uv) = frame_bytes.split_at(split);
                    let view = YuvView {
                        width: w,
                        height: h,
                        planes: YuvPlanes::Nv12(Nv12Planes {
                            y,
                            y_stride,
                            uv,
                            uv_stride,
                        }),
                        color,
                    };
                    if let Ok((slice, _xf)) = prep.preprocess_yuv(&view) {
                        assert_eq!(slice.len(), 3 * dw as usize * dh as usize);
                        assert!(slice.iter().all(|v| v.is_finite()));
                    }
                }
                1 => {
                    let third = frame_bytes.len() / 3;
                    let view = YuvView {
                        width: w,
                        height: h,
                        planes: YuvPlanes::Yuv420p(Yuv420pPlanes {
                            y: &frame_bytes[..third],
                            u: &frame_bytes[third..2 * third],
                            v: &frame_bytes[2 * third..],
                        }),
                        color,
                    };
                    if let Ok((slice, _xf)) = prep.preprocess_yuv(&view) {
                        assert_eq!(slice.len(), 3 * dw as usize * dh as usize);
                        assert!(slice.iter().all(|v| v.is_finite()));
                    }
                }
                _ => {
                    if let Ok((slice, _xf)) = prep.preprocess_rgba(frame_bytes, w, h) {
                        assert_eq!(slice.len(), 3 * dw as usize * dh as usize);
                        assert!(slice.iter().all(|v| v.is_finite()));
                    }
                }
            }
        }
    }
});
