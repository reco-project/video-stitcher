//! Stacked-video YUV420P grid packing/unpacking and replay recording.
//!
//! Maps N logical YUV420P camera tiles into a single grid-layout frame (`pack_yuv420p`)
//! and back (`unpack_yuv420p`). Decoding a stacked file uses `FileSource`
//! directly via [`crate::SourceSpec::StackedFile`] / `FileSource::with_stacked_grid`.

#[cfg(feature = "ffmpeg")]
pub mod encoder;
#[cfg(feature = "ffmpeg")]
pub mod replay;

use reco_core::source::Yuv420pFrame;
use thiserror::Error;

/// Grid layout for stacked-video packing (even tile dimensions for YUV420P).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridLayout {
    tile_width: u32,
    tile_height: u32,
    rows: u32,
    cols: u32,
}

impl GridLayout {
    /// Vertical stack (`n` rows × 1 column).
    pub fn vstack(width: u32, height: u32, n: u32) -> Option<Self> {
        Self::grid(width, height, n, 1)
    }

    /// Horizontal stack (1 row × `n` columns).
    pub fn hstack(width: u32, height: u32, n: u32) -> Option<Self> {
        Self::grid(width, height, 1, n)
    }

    /// Generic `rows × cols` grid. Returns `None` for zero or odd tile dimensions.
    pub fn grid(width: u32, height: u32, rows: u32, cols: u32) -> Option<Self> {
        (width > 0
            && height > 0
            && rows > 0
            && cols > 0
            && width.is_multiple_of(2)
            && height.is_multiple_of(2))
        .then_some(Self {
            tile_width: width,
            tile_height: height,
            rows,
            cols,
        })
    }

    /// Tile width in pixels.
    pub fn tile_width(&self) -> u32 {
        self.tile_width
    }

    /// Tile height in pixels.
    pub fn tile_height(&self) -> u32 {
        self.tile_height
    }

    /// Number of rows.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> u32 {
        self.cols
    }

    /// Total tile capacity (`rows * cols`).
    pub fn capacity(&self) -> u32 {
        self.rows * self.cols
    }

    /// Packed frame width in pixels.
    pub fn packed_width(&self) -> u32 {
        self.cols * self.tile_width
    }

    /// Packed frame height in pixels.
    pub fn packed_height(&self) -> u32 {
        self.rows * self.tile_height
    }
}

/// Errors from stacked-video pack / unpack operations (`Clone + Send + Sync`).
#[derive(Debug, Clone, Error)]
pub enum StackError {
    /// Caller supplied more tiles than the layout's capacity.
    #[error("too many tiles: layout holds {capacity}, got {got}")]
    TooManyTiles {
        /// The layout's `rows * cols`.
        capacity: u32,
        /// How many tiles the caller passed.
        got: usize,
    },
    /// A tile's dimensions do not match `tile_width × tile_height`.
    #[error("tile {index} dimensions {got_w}x{got_h} != layout {expected_w}x{expected_h}")]
    TileDimensionMismatch {
        /// Zero-based tile index.
        index: usize,
        /// Actual width.
        got_w: u32,
        /// Actual height.
        got_h: u32,
        /// Expected width.
        expected_w: u32,
        /// Expected height.
        expected_h: u32,
    },
    /// Packed frame dimensions do not match the layout.
    #[error("packed frame dimensions {got_w}x{got_h} != layout {expected_w}x{expected_h}")]
    PackedDimensionMismatch {
        /// Actual width.
        got_w: u32,
        /// Actual height.
        got_h: u32,
        /// Expected width.
        expected_w: u32,
        /// Expected height.
        expected_h: u32,
    },
    /// A frame plane's byte length does not match YUV420P expectations.
    #[error("tile {index} plane {plane} size {got} != expected {expected}")]
    TilePlaneSizeMismatch {
        /// Tile index (`usize::MAX` for a whole packed frame).
        index: usize,
        /// Plane name (`"y"`, `"u"`, or `"v"`).
        plane: &'static str,
        /// Actual byte length.
        got: usize,
        /// Expected byte length.
        expected: usize,
    },
}

fn check_planes(frame: &Yuv420pFrame, w: usize, h: usize, index: usize) -> Result<(), StackError> {
    let uv = (w / 2) * (h / 2);
    for (plane, got, expected) in [
        ("y", frame.y.len(), w * h),
        ("u", frame.u.len(), uv),
        ("v", frame.v.len(), uv),
    ] {
        if got != expected {
            return Err(StackError::TilePlaneSizeMismatch {
                index,
                plane,
                got,
                expected,
            });
        }
    }
    Ok(())
}

/// Pack row-major YUV420P tiles into a single grid frame (empty slots become mid-grey `128`).
pub fn pack_yuv420p(
    layout: &GridLayout,
    tiles: &[Option<&Yuv420pFrame>],
) -> Result<Yuv420pFrame, StackError> {
    if tiles.len() > layout.capacity() as usize {
        return Err(StackError::TooManyTiles {
            capacity: layout.capacity(),
            got: tiles.len(),
        });
    }
    let (tw, th) = (layout.tile_width as usize, layout.tile_height as usize);
    for (i, slot) in tiles.iter().enumerate() {
        if let Some(t) = slot {
            if t.width != layout.tile_width || t.height != layout.tile_height {
                return Err(StackError::TileDimensionMismatch {
                    index: i,
                    got_w: t.width,
                    got_h: t.height,
                    expected_w: layout.tile_width,
                    expected_h: layout.tile_height,
                });
            }
            check_planes(t, tw, th, i)?;
        }
    }

    let (pw, ph) = (
        layout.packed_width() as usize,
        layout.packed_height() as usize,
    );
    let mut y = vec![128u8; pw * ph];
    let mut u = vec![128u8; (pw / 2) * (ph / 2)];
    let mut v = vec![128u8; (pw / 2) * (ph / 2)];
    for (i, slot) in tiles.iter().enumerate() {
        if let Some(t) = slot {
            let (row, col) = (i as u32 / layout.cols, i as u32 % layout.cols);
            blit_tile(&t.y, tw, th, col, row, &mut y, pw, true);
            blit_tile(&t.u, tw / 2, th / 2, col, row, &mut u, pw / 2, true);
            blit_tile(&t.v, tw / 2, th / 2, col, row, &mut v, pw / 2, true);
        }
    }
    let timestamp_us = tiles.iter().flatten().next().map_or(0, |t| t.timestamp_us);
    Ok(Yuv420pFrame {
        y,
        u,
        v,
        width: layout.packed_width(),
        height: layout.packed_height(),
        timestamp_us,
    })
}

/// Unpack all `layout.capacity()` row-major tiles from a packed YUV420P frame.
pub fn unpack_yuv420p(
    layout: &GridLayout,
    packed: &Yuv420pFrame,
) -> Result<Vec<Yuv420pFrame>, StackError> {
    if packed.width != layout.packed_width() || packed.height != layout.packed_height() {
        return Err(StackError::PackedDimensionMismatch {
            got_w: packed.width,
            got_h: packed.height,
            expected_w: layout.packed_width(),
            expected_h: layout.packed_height(),
        });
    }
    let (pw, ph) = (
        layout.packed_width() as usize,
        layout.packed_height() as usize,
    );
    check_planes(packed, pw, ph, usize::MAX)?;
    let (tw, th) = (layout.tile_width as usize, layout.tile_height as usize);

    let mut out = Vec::with_capacity(layout.capacity() as usize);
    for i in 0..layout.capacity() {
        let (row, col) = (i / layout.cols, i % layout.cols);
        let mut y = vec![0u8; tw * th];
        let mut u = vec![0u8; (tw / 2) * (th / 2)];
        let mut v = vec![0u8; (tw / 2) * (th / 2)];
        blit_tile(&packed.y, tw, th, col, row, &mut y, pw, false);
        blit_tile(&packed.u, tw / 2, th / 2, col, row, &mut u, pw / 2, false);
        blit_tile(&packed.v, tw / 2, th / 2, col, row, &mut v, pw / 2, false);
        out.push(Yuv420pFrame {
            y,
            u,
            v,
            width: layout.tile_width,
            height: layout.tile_height,
            timestamp_us: packed.timestamp_us,
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn blit_tile(
    src: &[u8],
    tw: usize,
    th: usize,
    col: u32,
    row: u32,
    dst: &mut [u8],
    packed_stride: usize,
    into_packed: bool,
) {
    let (ox, oy) = (col as usize * tw, row as usize * th);
    for r in 0..th {
        let tile_off = r * tw;
        let pack_off = (oy + r) * packed_stride + ox;
        if into_packed {
            dst[pack_off..pack_off + tw].copy_from_slice(&src[tile_off..tile_off + tw]);
        } else {
            dst[tile_off..tile_off + tw].copy_from_slice(&src[pack_off..pack_off + tw]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(w: u32, h: u32, y: u8, u: u8, v: u8, ts: i64) -> Yuv420pFrame {
        Yuv420pFrame {
            y: vec![y; (w * h) as usize],
            u: vec![u; ((w / 2) * (h / 2)) as usize],
            v: vec![v; ((w / 2) * (h / 2)) as usize],
            width: w,
            height: h,
            timestamp_us: ts,
        }
    }

    #[test]
    fn layout_validation_and_pack_unpack_roundtrip() {
        assert!(GridLayout::vstack(1920, 1080, 2).is_some());
        assert!(GridLayout::vstack(1921, 1080, 2).is_none());
        assert!(GridLayout::vstack(1920, 1079, 2).is_none());
        assert!(GridLayout::vstack(0, 1080, 2).is_none());
        assert!(GridLayout::hstack(640, 480, 3).unwrap().packed_width() == 1920);

        let layout = GridLayout::vstack(64, 64, 3).unwrap();
        let a = fill(64, 64, 100, 120, 140, 1000);
        let b = fill(64, 64, 200, 60, 90, 2000);
        let packed = pack_yuv420p(&layout, &[Some(&a), Some(&b), None]).unwrap();
        assert_eq!(
            (packed.width, packed.height, packed.timestamp_us),
            (64, 192, 1000)
        );
        let tiles = unpack_yuv420p(&layout, &packed).unwrap();
        assert_eq!((&tiles[0].y, &tiles[0].u, &tiles[0].v), (&a.y, &a.u, &a.v));
        assert_eq!((&tiles[1].y, &tiles[1].u, &tiles[1].v), (&b.y, &b.u, &b.v));
        assert!(
            tiles[2]
                .y
                .iter()
                .chain(&tiles[2].u)
                .chain(&tiles[2].v)
                .all(|&x| x == 128)
        );

        let g3 = GridLayout::grid(32, 32, 3, 3).unwrap();
        let nine: Vec<_> = (0..9).map(|i| fill(32, 32, i * 20, 128, 128, 0)).collect();
        let slots: Vec<_> = nine.iter().map(Some).collect();
        let p9 = pack_yuv420p(&g3, &slots).unwrap();
        let u9 = unpack_yuv420p(&g3, &p9).unwrap();
        for (i, t) in u9.iter().enumerate() {
            assert_eq!(t.y[0], i as u8 * 20);
        }

        let v2 = GridLayout::vstack(64, 64, 2).unwrap();
        assert!(matches!(
            pack_yuv420p(&v2, &[Some(&a), Some(&a), Some(&a)]),
            Err(StackError::TooManyTiles {
                capacity: 2,
                got: 3
            })
        ));
        let wrong = fill(128, 64, 0, 0, 0, 0);
        assert!(matches!(
            pack_yuv420p(&v2, &[Some(&a), Some(&wrong)]),
            Err(StackError::TileDimensionMismatch { index: 1, .. })
        ));
        assert!(matches!(
            unpack_yuv420p(&v2, &a),
            Err(StackError::PackedDimensionMismatch { .. })
        ));
    }
}
