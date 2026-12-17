//! Integration tests for stacked-video pack/unpack, `FileSource` with `StackedGrid`,
//! `ReplayRecordingSource`, mid-write flushing, and exact frame seeking.

#![cfg(feature = "ffmpeg")]

mod common;

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::fixtures::mean;
use ffmpeg_next::color::{Primaries, Space, TransferCharacteristic};
use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::geometry::RenderPose;
use reco_core::projection::CameraRig;
use reco_core::render::color::YuvMatrix;
use reco_core::render::planes::Yuv420pPlanes;
use reco_core::render::viewport::ViewportSize;
use reco_core::source::{
    FrameSet, FrameSource, SourceError, SourceFrame, SourceInfo, StreamLayout, Yuv420pData,
    Yuv420pFrame,
};
use reco_core::stitch::CpuExecutor;
use reco_io::ffmpeg::ColorMetadata;
use reco_io::output::{Container, Quality, QualityPreset};
use reco_io::stacked_video::encoder::{StackedEncoder, StackedEncoderConfig};
use reco_io::stacked_video::replay::{ReplayRecordingSource, ReplaySource};
use reco_io::stacked_video::{GridLayout, pack_yuv420p, unpack_yuv420p};
use reco_io::{FileInput, FileSource, SourceOpenOptions, SourceSpec, StackedGrid};

const TILE_W: u32 = 320;
const TILE_H: u32 = 240;
const N_FRAMES: usize = 60;

fn open_stacked(path: &Path, software_decode: bool) -> Result<FileSource, SourceError> {
    FileSource::open_host(
        &[FileInput::single(path)],
        reco_core::calibration::FrameSync::ZERO,
        software_decode,
    )?
    .with_stacked_grid(StackedGrid {
        rows: 2,
        cols: 1,
        cameras: 2,
    })
}

fn next_unpacked(
    src: &mut FileSource,
    layout: &GridLayout,
) -> Result<Option<Vec<Yuv420pFrame>>, SourceError> {
    let Some(frame) = src.next_frame()? else {
        return Ok(None);
    };
    let yuv = match frame.images {
        FrameSet::Yuv420p(streams) => {
            let data = Arc::try_unwrap(streams.into_iter().next().unwrap())
                .unwrap_or_else(|a| (*a).clone());
            Yuv420pFrame {
                width: data.size.0,
                height: data.size.1,
                y: data.y,
                u: data.u,
                v: data.v,
                timestamp_us: frame.pts_us.unwrap_or(0),
            }
        }
        FrameSet::Nv12(streams) => {
            let data = &streams[0];
            let (u, v): (Vec<u8>, Vec<u8>) = data
                .uv
                .chunks_exact(2)
                .map(|pair| (pair[0], pair[1]))
                .unzip();
            Yuv420pFrame {
                width: data.size.0,
                height: data.size.1,
                y: data.y.clone(),
                u,
                v,
                timestamp_us: frame.pts_us.unwrap_or(0),
            }
        }
        _ => panic!("expected host Yuv420p or Nv12"),
    };
    Ok(Some(unpack_yuv420p(layout, &yuv).unwrap()))
}

struct UnpackedReplaySource {
    inner: FileSource,
    layout: GridLayout,
    exhausted: bool,
}

impl FrameSource for UnpackedReplaySource {
    fn info(&self) -> SourceInfo {
        let mut info = self.inner.info();
        info.layout =
            StreamLayout::separate(vec![
                (self.layout.tile_width(), self.layout.tile_height());
                2
            ]);
        info
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        let Some(tiles) = next_unpacked(&mut self.inner, &self.layout)? else {
            self.exhausted = true;
            return Ok(None);
        };
        Ok(Some(SourceFrame::untimed(FrameSet::Yuv420p(
            tiles
                .into_iter()
                .map(|t| {
                    Yuv420pData {
                        y: t.y,
                        u: t.u,
                        v: t.v,
                        size: (t.width, t.height),
                    }
                    .into()
                })
                .collect(),
        ))))
    }
    fn is_exhausted(&self) -> bool {
        self.exhausted
    }
    fn yuv_matrix(&self) -> YuvMatrix {
        self.inner.yuv_matrix()
    }
    fn is_full_range(&self) -> bool {
        self.inner.is_full_range()
    }
}

impl ReplaySource for UnpackedReplaySource {
    fn replay_color_metadata(&self) -> ColorMetadata {
        self.inner.color_metadata()
    }
}

fn synthetic_tile(frame_idx: usize, tile_idx: usize) -> Yuv420pFrame {
    let (yw, yh) = (TILE_W as usize, TILE_H as usize);
    Yuv420pFrame {
        y: vec![64u8.wrapping_add((frame_idx as u8) % 128); yw * yh],
        u: vec![if tile_idx == 0 { 96 } else { 160 }; (yw / 2) * (yh / 2)],
        v: vec![if tile_idx == 0 { 160 } else { 96 }; (yw / 2) * (yh / 2)],
        width: TILE_W,
        height: TILE_H,
        timestamp_us: (frame_idx as i64) * 33_333,
    }
}

fn encoder_config(container: Container) -> StackedEncoderConfig {
    let base = StackedEncoderConfig::default();
    StackedEncoderConfig {
        inner: reco_io::ffmpeg::encoder::EncoderConfig {
            encoder_name: Some("libx264".into()),
            container,
            quality: Quality::Preset(QualityPreset::Fast),
            gop_size: Some(10),
            ..base.inner
        },
        fps: base.fps,
        full_range: false,
    }
}

#[test]
fn pack_unpack_and_replay_color_range_and_hlg_preservation() {
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).unwrap();
    let (left, right) = (synthetic_tile(7, 0), synthetic_tile(7, 1));
    let tiles = unpack_yuv420p(
        &layout,
        &pack_yuv420p(&layout, &[Some(&left), Some(&right)]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        (&tiles[0].y, &tiles[0].u, &tiles[0].v),
        (&left.y, &left.u, &left.v)
    );
    assert_eq!(
        (&tiles[1].y, &tiles[1].u, &tiles[1].v),
        (&right.y, &right.u, &right.v)
    );

    let dir = tempfile::tempdir().unwrap();
    for name in ["libx264", "libx265"] {
        for full_range in [false, true] {
            let path = dir.path().join(format!("{name}-{full_range}.mkv"));
            let mut cfg = encoder_config(Container::Mkv);
            cfg.inner.encoder_name = Some(name.into());
            cfg.inner.codec = None;
            cfg.full_range = full_range;
            let mut w = StackedEncoder::new(layout, &path, cfg.clone()).unwrap();
            let (l, r) = (synthetic_tile(0, 0), synthetic_tile(0, 1));
            w.push_all(&[&l, &r]).unwrap();
            w.finish().unwrap();
            let src = open_stacked(&path, false).unwrap();
            assert_eq!(src.is_full_range(), full_range);
            let replay_path = dir.path().join(format!("{name}-{full_range}-r.mkv"));
            cfg.full_range = !full_range;
            let mut rec = ReplayRecordingSource::wrap(
                Box::new(UnpackedReplaySource {
                    inner: src,
                    layout,
                    exhausted: false,
                }),
                &replay_path,
                cfg,
            )
            .unwrap();
            assert!(rec.next_frame().unwrap().is_some() && rec.next_frame().unwrap().is_none());
            drop(rec);

            let input = ffmpeg_next::format::input(&replay_path).unwrap();
            let params = input
                .streams()
                .best(ffmpeg_next::media::Type::Video)
                .unwrap()
                .parameters();
            // SAFETY: owned parameters remain live during inspection.
            assert_eq!(
                unsafe { (*params.as_ptr()).color_space },
                ffmpeg_next::ffi::AVColorSpace::AVCOL_SPC_UNSPECIFIED
            );
            let mut replay = open_stacked(&replay_path, false).unwrap();
            assert_eq!(replay.is_full_range(), full_range);
            let frames = next_unpacked(&mut replay, &layout).unwrap().unwrap();
            for (a, e) in frames.iter().zip([&l, &r]) {
                assert!((mean(&a.y) - mean(&e.y)).abs() <= 3.0);
                assert!((mean(&a.u) - mean(&e.u)).abs() <= 3.0);
                assert!((mean(&a.v) - mean(&e.v)).abs() <= 3.0);
            }
        }
    }

    // HLG colourimetry preserved; explicit matrix mismatch rejected without creating file.
    let (hlg_src, hlg_replay, rejected) = (
        dir.path().join("hlg.mkv"),
        dir.path().join("hlg-replay.mkv"),
        dir.path().join("bad.mkv"),
    );
    let metadata = ColorMetadata {
        primaries: Some(Primaries::BT2020),
        transfer: Some(TransferCharacteristic::ARIB_STD_B67),
        space: Some(Space::BT2020NCL),
        ..Default::default()
    };
    let mut cfg = encoder_config(Container::Mkv);
    cfg.inner.color_metadata = metadata;
    let mut w = StackedEncoder::new(layout, &hlg_src, cfg.clone()).unwrap();
    w.push_all(&[&synthetic_tile(0, 0), &synthetic_tile(0, 1)])
        .unwrap();
    w.finish().unwrap();

    let src = open_stacked(&hlg_src, false).unwrap();
    assert_eq!(src.color_metadata(), metadata);
    cfg.inner.color_metadata = ColorMetadata::default();
    let mut rec = ReplayRecordingSource::wrap(
        Box::new(UnpackedReplaySource {
            inner: src,
            layout,
            exhausted: false,
        }),
        &hlg_replay,
        cfg.clone(),
    )
    .unwrap();
    assert!(rec.next_frame().unwrap().is_some());
    rec.finish().unwrap();
    let mut reopened = open_stacked(&hlg_replay, false).unwrap();
    assert_eq!(
        (reopened.color_metadata(), reopened.yuv_matrix()),
        (metadata, YuvMatrix::Bt2020Ncl)
    );
    assert!(next_unpacked(&mut reopened, &layout).unwrap().is_some());

    cfg.inner.color_metadata.space = Some(Space::BT709);
    let err = ReplayRecordingSource::wrap(
        Box::new(UnpackedReplaySource {
            inner: open_stacked(&hlg_src, false).unwrap(),
            layout,
            exhausted: false,
        }),
        &rejected,
        cfg,
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("replay color matrix") && !rejected.exists());
}

#[test]
fn stacked_file_source_matches_unpacked_stitch_and_supports_mid_write_and_exact_seek() {
    let dir = tempfile::tempdir().unwrap();
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).unwrap();

    // 1. Packed single-stream CpuExecutor matches unpacked separate-stream stitch byte-for-byte,
    //    and wrapping an already-packed FileSource inside ReplayRecordingSource fails fast.
    let zc_path = dir.path().join("zc.mkv");
    let mut w = StackedEncoder::new(layout, &zc_path, encoder_config(Container::Mkv)).unwrap();
    w.push_all(&[&synthetic_tile(0, 0), &synthetic_tile(0, 1)])
        .unwrap();
    w.finish().unwrap();
    assert!(
        ReplayRecordingSource::wrap(
            Box::new(open_stacked(&zc_path, true).unwrap()),
            &dir.path().join("reject.mkv"),
            encoder_config(Container::Mkv),
        )
        .is_err()
    );

    let mut packed_src = SourceSpec::stacked_file(&zc_path, 2, 1, 2)
        .unwrap()
        .open(SourceOpenOptions::batch().with_software_decode(true))
        .unwrap();
    let packed_info = packed_src.info();
    assert!(
        packed_info.layout.is_packed()
            && packed_info.stream_count() == 1
            && packed_info.camera_count() == 2
    );
    let FrameSet::Yuv420p(packed_streams) = packed_src.next_frame().unwrap().unwrap().images else {
        panic!("expected Yuv420p");
    };
    assert_eq!(packed_streams[0].size, (TILE_W, TILE_H * 2));

    let mut unpacked_src = UnpackedReplaySource {
        inner: open_stacked(&zc_path, true).unwrap(),
        layout,
        exhausted: false,
    };
    let unpacked_info = unpacked_src.info();
    let FrameSet::Yuv420p(unpacked_streams) = unpacked_src.next_frame().unwrap().unwrap().images
    else {
        panic!("expected Yuv420p");
    };
    let lens = Lens {
        width: TILE_W,
        height: TILE_H,
        fx: 160.0,
        fy: 160.0,
        cx: 160.0,
        cy: 120.0,
        distortion: [0.0; 4],
        correction: 1.0,
    };
    let cal = Calibration::new(
        vec![lens.clone(), lens],
        CameraRig::dual_yaw(60.0_f64.to_radians(), 4.0_f32.to_radians()),
        Framing::default(),
    );
    let vp = ViewportSize {
        width: 160,
        height: 90,
    };
    let pose = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 90.0,
    };
    fn to_planes(s: &[Arc<Yuv420pData>]) -> Vec<Yuv420pPlanes<'_>> {
        s.iter()
            .map(|d| Yuv420pPlanes {
                y: &d.y,
                u: &d.u,
                v: &d.v,
            })
            .collect()
    }
    let out_p = CpuExecutor::new(cal.clone(), vp.clone(), packed_info.layout, false)
        .unwrap()
        .stitch_yuv(&to_planes(&packed_streams), pose)
        .unwrap();
    let out_u = CpuExecutor::new(cal, vp, unpacked_info.layout, false)
        .unwrap()
        .stitch_yuv(&to_planes(&unpacked_streams), pose)
        .unwrap();
    assert_eq!(out_p, out_u);

    // 2. Roundtrip + mid-write partial reads for MKV and fMP4; negative case for plain MP4.
    for (container, name) in [
        (Container::Mkv, "rw.mkv"),
        (Container::Mp4Fragmented, "rw.mp4"),
    ] {
        let path = dir.path().join(name);
        let mut enc = StackedEncoder::new(layout, &path, encoder_config(container)).unwrap();
        for i in 0..(N_FRAMES / 2) {
            let (l, r) = (synthetic_tile(i, 0), synthetic_tile(i, 1));
            enc.push(&[Some(&l), Some(&r)]).unwrap();
        }
        enc.flush().unwrap();
        let mut mid = open_stacked(&path, true).unwrap();
        let mut seen = 0;
        while let Some(t) = next_unpacked(&mut mid, &layout).unwrap() {
            assert!(t[0].y[0].abs_diff(synthetic_tile(seen, 0).y[0]) <= 4);
            assert!(mean(&t[0].v) > mean(&t[0].u) && mean(&t[1].u) > mean(&t[1].v));
            seen += 1;
        }
        assert!(seen > 0);
        drop(mid);
        for i in (N_FRAMES / 2)..N_FRAMES {
            let (l, r) = (synthetic_tile(i, 0), synthetic_tile(i, 1));
            enc.push(&[Some(&l), Some(&r)]).unwrap();
        }
        enc.finish().unwrap();
        enc.flush().unwrap();
        let mut final_src = open_stacked(&path, true).unwrap();
        let mut total = 0;
        while next_unpacked(&mut final_src, &layout).unwrap().is_some() {
            total += 1;
        }
        assert_eq!(total, N_FRAMES, "{name}");
    }
    let plain = dir.path().join("plain.mp4");
    let mut enc = StackedEncoder::new(layout, &plain, encoder_config(Container::Mp4)).unwrap();
    for i in 0..N_FRAMES {
        let (l, r) = (synthetic_tile(i, 0), synthetic_tile(i, 1));
        enc.push(&[Some(&l), Some(&r)]).unwrap();
    }
    assert!(
        open_stacked(&plain, true).is_err(),
        "plain MP4 unreadable mid-write"
    );
    enc.finish().unwrap();
    let mut plain_src = open_stacked(&plain, true).unwrap();
    let mut count = 0;
    while next_unpacked(&mut plain_src, &layout).unwrap().is_some() {
        count += 1;
    }
    assert_eq!(count, N_FRAMES);

    // 3. Non-blocking try_next_frame playback + exact GOP-30 frame seeking.
    let seek_path = dir.path().join("gop30.mp4");
    let mut cfg = encoder_config(Container::Mp4);
    cfg.inner.gop_size = Some(30);
    cfg.fps = Some((10, 1));
    let mut enc = StackedEncoder::new(layout, &seek_path, cfg).unwrap();
    for i in 0..45usize {
        let tile = Yuv420pFrame {
            y: vec![(32 + 4 * i) as u8; (TILE_W * TILE_H) as usize],
            u: vec![128; (TILE_W * TILE_H / 4) as usize],
            v: vec![128; (TILE_W * TILE_H / 4) as usize],
            width: TILE_W,
            height: TILE_H,
            timestamp_us: (i as i64) * 100_000,
        };
        enc.push_all(&[&tile, &tile]).unwrap();
    }
    enc.finish().unwrap();

    let mut src = SourceSpec::stacked_file(&seek_path, 2, 1, 2)
        .unwrap()
        .open(SourceOpenOptions::interactive().with_software_decode(true))
        .unwrap();
    src.start_decoding();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut lumas = Vec::new();
    while !src.is_exhausted() {
        assert!(Instant::now() < deadline);
        match src.try_next_frame().unwrap() {
            Some(f) => {
                let FrameSet::Yuv420p(s) = f.images else {
                    panic!("Yuv420p")
                };
                lumas.push(mean(&s[0].y));
            }
            None => std::thread::sleep(Duration::from_millis(2)),
        }
    }
    assert_eq!(lumas.len(), 45);
    for (idx, got) in lumas.iter().enumerate() {
        assert!((got - (32 + 4 * idx) as f64).abs() <= 2.5);
    }
    for target in [5u64, 17, 35, 17, 5, 0] {
        src.seek(target).unwrap();
        let FrameSet::Yuv420p(s) = src.next_frame().unwrap().unwrap().images else {
            panic!("Yuv420p")
        };
        assert!(
            (mean(&s[0].y) - (32 + 4 * target) as f64).abs() <= 2.5,
            "seek({target})"
        );
    }
}

#[test]
fn direct_two_camera_nv12_replay_preserves_camera_order_chroma_and_range() {
    use reco_core::source::Nv12Data;
    use std::collections::VecDeque;

    struct DirectNv12Source {
        frames: VecDeque<SourceFrame>,
        total: u64,
        full_range: bool,
    }
    impl FrameSource for DirectNv12Source {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: StreamLayout::separate(vec![(TILE_W, TILE_H); 2]),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: Some(self.total),
            }
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            Ok(self.frames.pop_front())
        }
        fn is_exhausted(&self) -> bool {
            self.frames.is_empty()
        }
        fn is_full_range(&self) -> bool {
            self.full_range
        }
    }
    impl ReplaySource for DirectNv12Source {
        fn replay_color_metadata(&self) -> ColorMetadata {
            ColorMetadata::default()
        }
    }

    let make_nv12 = |y_val: u8, u_val: u8, v_val: u8| -> Arc<Nv12Data> {
        let (w, h) = (TILE_W as usize, TILE_H as usize);
        let mut uv = Vec::with_capacity(w * (h / 2));
        for _ in 0..(w / 2) * (h / 2) {
            uv.push(u_val);
            uv.push(v_val);
        }
        Arc::new(Nv12Data {
            size: (TILE_W, TILE_H),
            y: vec![y_val; w * h],
            uv,
        })
    };

    let dir = tempfile::tempdir().unwrap();
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).unwrap();
    for full_range in [false, true] {
        // Distinct luma and opposite U/V chroma per camera catch camera swaps or U/V swaps.
        let cam0 = make_nv12(80, 64, 200);
        let cam1 = make_nv12(180, 200, 64);
        let frames: VecDeque<SourceFrame> = (0..3i64)
            .map(|i| SourceFrame {
                images: FrameSet::Nv12(vec![Arc::clone(&cam0), Arc::clone(&cam1)]),
                pts_us: Some(i * 33_333),
                capture: None,
            })
            .collect();
        let replay_path = dir.path().join(format!("nv12-direct-{full_range}.mkv"));
        let mut cfg = encoder_config(Container::Mkv);
        cfg.full_range = !full_range; // Must be overridden by source.is_full_range().
        let total = frames.len() as u64;
        let mut rec = ReplayRecordingSource::wrap(
            Box::new(DirectNv12Source {
                frames,
                total,
                full_range,
            }),
            &replay_path,
            cfg,
        )
        .unwrap();
        let mut pulled = 0;
        while let Some(f) = rec.next_frame().unwrap() {
            assert!(matches!(f.images, FrameSet::Nv12(ref c) if c.len() == 2));
            pulled += 1;
        }
        assert_eq!(pulled, 3);
        rec.finish().unwrap();

        let mut reopened = open_stacked(&replay_path, false).unwrap();
        assert_eq!(reopened.is_full_range(), full_range);
        let tiles = next_unpacked(&mut reopened, &layout).unwrap().unwrap();
        assert_eq!(tiles.len(), 2);
        assert!(
            (mean(&tiles[0].y) - 80.0).abs() <= 4.0
                && (mean(&tiles[0].u) - 64.0).abs() <= 4.0
                && (mean(&tiles[0].v) - 200.0).abs() <= 4.0,
            "camera 0 NV12 mismatch (full_range={full_range}): y={} u={} v={}",
            mean(&tiles[0].y),
            mean(&tiles[0].u),
            mean(&tiles[0].v),
        );
        assert!(
            (mean(&tiles[1].y) - 180.0).abs() <= 4.0
                && (mean(&tiles[1].u) - 200.0).abs() <= 4.0
                && (mean(&tiles[1].v) - 64.0).abs() <= 4.0,
            "camera 1 NV12 mismatch (full_range={full_range}): y={} u={} v={}",
            mean(&tiles[1].y),
            mean(&tiles[1].u),
            mean(&tiles[1].v),
        );
    }
}
