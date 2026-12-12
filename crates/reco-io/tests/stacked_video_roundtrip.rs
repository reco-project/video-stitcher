//! Integration tests for the stacked-video encoder / source.
//!
//! Covers replay-during-recording's load-bearing requirement: a reader
//! opened on the same path while the writer is still writing must see
//! already-flushed fragments. Enabled whenever the `ffmpeg` feature
//! is on (default); run directly with:
//!
//! ```bash
//! cargo test -p reco-io --test stacked_video_roundtrip
//! ```

#![cfg(feature = "ffmpeg")]

use reco_core::source::Yuv420pFrame;
use reco_io::output::{Container, Quality, QualityPreset};
use reco_io::stacked_video::encoder::{StackedEncoder, StackedEncoderConfig};
use reco_io::stacked_video::source::StackedSource;
use reco_io::stacked_video::{GridLayout, pack_yuv420p, unpack_yuv420p};

const TILE_W: u32 = 320;
const TILE_H: u32 = 240;
const N_FRAMES: usize = 60;

/// Adapts a packed [`StackedSource`] into a 2-stream separate [`ReplaySource`]
/// by unpacking each frame via [`StackedSource::next_tuple`].
///
/// Used by replay-recording tests that need a real FFmpeg-decoded 2-camera
/// source carrying specific colourimetry/range tags.
struct UnpackedReplaySource {
    inner: StackedSource,
    tile_size: (u32, u32),
    exhausted: bool,
}

impl UnpackedReplaySource {
    fn new(inner: StackedSource) -> Self {
        let tile_size = (inner.layout().tile_width(), inner.layout().tile_height());
        Self {
            inner,
            tile_size,
            exhausted: false,
        }
    }
}

impl reco_core::source::FrameSource for UnpackedReplaySource {
    fn info(&self) -> reco_core::source::SourceInfo {
        let mut info = self.inner.info();
        info.layout = reco_core::source::StreamLayout::separate(vec![self.tile_size; 2]);
        info
    }

    fn next_frame(
        &mut self,
    ) -> Result<Option<reco_core::source::SourceFrame>, reco_core::source::SourceError> {
        let Some(tiles) =
            self.inner
                .next_tuple()
                .map_err(|e| reco_core::source::SourceError::Read {
                    reason: e.to_string(),
                })?
        else {
            self.exhausted = true;
            return Ok(None);
        };
        let images = reco_core::source::FrameSet::Yuv420p(
            tiles
                .into_iter()
                .map(|t| {
                    reco_core::source::Yuv420pData {
                        y: t.y,
                        u: t.u,
                        v: t.v,
                        size: (t.width, t.height),
                    }
                    .into()
                })
                .collect(),
        );
        Ok(Some(reco_core::source::SourceFrame::untimed(images)))
    }

    fn is_exhausted(&self) -> bool {
        self.exhausted
    }

    fn yuv_matrix(&self) -> reco_core::render::color::YuvMatrix {
        self.inner.yuv_matrix()
    }

    fn is_full_range(&self) -> bool {
        self.inner.is_full_range()
    }
}

impl reco_io::stacked_video::replay::ReplaySource for UnpackedReplaySource {
    fn replay_color_metadata(&self) -> reco_io::ffmpeg::ColorMetadata {
        self.inner.color_metadata()
    }
}

#[test]
fn raw_replay_preserves_range_and_planes_without_assigning_a_matrix() {
    use reco_core::source::FrameSource;
    use reco_io::stacked_video::replay::ReplayRecordingSource;
    let dir = tempfile::tempdir().unwrap();
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).unwrap();
    for name in ["libx264", "libx265"] {
        for full_range in [false, true] {
            let path = dir.path().join(format!("{name}-{full_range}.mkv"));
            let mut config = encoder_config(Container::Mkv);
            config.inner.encoder_name = Some(name.into());
            config.inner.codec = None;
            config.full_range = full_range;
            let mut writer = StackedEncoder::new(layout, &path, config.clone()).unwrap();
            let left = synthetic_tile(0, 0);
            let right = synthetic_tile(0, 1);
            writer.push_all(&[&left, &right]).unwrap();
            writer.finish().unwrap();
            drop(writer);
            let source = StackedSource::open(layout, &path).unwrap();
            assert_eq!(source.is_full_range(), full_range);
            let replay_path = dir.path().join(format!("{name}-{full_range}-replay.mkv"));
            config.full_range = !full_range;
            let mut recording = ReplayRecordingSource::wrap(
                Box::new(UnpackedReplaySource::new(source)),
                &replay_path,
                config,
            )
            .unwrap();
            assert!(recording.next_frame().unwrap().is_some());
            assert!(recording.next_frame().unwrap().is_none());
            drop(recording);
            let input = ffmpeg_next::format::input(&replay_path).unwrap();
            let parameters = input
                .streams()
                .best(ffmpeg_next::media::Type::Video)
                .unwrap()
                .parameters();
            // SAFETY: the parameters are owned and remain live during inspection.
            assert_eq!(
                unsafe { (*parameters.as_ptr()).color_space },
                ffmpeg_next::ffi::AVColorSpace::AVCOL_SPC_UNSPECIFIED
            );
            let mut replay = StackedSource::open(layout, &replay_path).unwrap();
            assert_eq!(replay.is_full_range(), full_range);
            let frames = replay.next_tuple().unwrap().unwrap();
            for (actual, expected) in frames.iter().zip([&left, &right]) {
                for (a, e) in [
                    (&actual.y, &expected.y),
                    (&actual.u, &expected.u),
                    (&actual.v, &expected.v),
                ] {
                    assert!((mean(a) - mean(e)).abs() <= 3.0);
                }
            }
        }
    }
}

#[test]
fn replay_wrapper_preserves_source_hlg_and_rejects_an_explicit_matrix_mismatch() {
    use ffmpeg_next::color::{Primaries, Space, TransferCharacteristic};
    use reco_core::{render::color::YuvMatrix, source::FrameSource};
    use reco_io::{ffmpeg::ColorMetadata, stacked_video::replay::ReplayRecordingSource};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source.mkv");
    let replay = dir.path().join("replay.mkv");
    let rejected = dir.path().join("mismatched.mkv");
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).unwrap();
    let metadata = ColorMetadata {
        primaries: Some(Primaries::BT2020),
        transfer: Some(TransferCharacteristic::ARIB_STD_B67),
        space: Some(Space::BT2020NCL),
    };
    let mut config = encoder_config(Container::Mkv);
    config.inner.color_metadata = metadata;
    let mut writer = StackedEncoder::new(layout, &path, config.clone()).unwrap();
    writer
        .push_all(&[&synthetic_tile(0, 0), &synthetic_tile(0, 1)])
        .unwrap();
    writer.finish().unwrap();

    let source = StackedSource::open(layout, &path).unwrap();
    assert_eq!(source.color_metadata(), metadata);
    config.inner.color_metadata = ColorMetadata::default();
    let mut recording = ReplayRecordingSource::wrap(
        Box::new(UnpackedReplaySource::new(source)),
        &replay,
        config.clone(),
    )
    .unwrap();
    assert!(recording.next_frame().unwrap().is_some());
    recording.finish().unwrap();
    let mut reopened = StackedSource::open(layout, &replay).unwrap();
    assert_eq!(reopened.color_metadata(), metadata);
    assert_eq!(reopened.yuv_matrix(), YuvMatrix::Bt2020Ncl);
    assert!(reopened.next_tuple().unwrap().is_some());

    config.inner.color_metadata.space = Some(Space::BT709);
    let source = StackedSource::open(layout, &path).unwrap();
    let error = ReplayRecordingSource::wrap(
        Box::new(UnpackedReplaySource::new(source)),
        &rejected,
        config,
    )
    .err()
    .expect("explicit mismatch must be rejected");
    assert!(error.to_string().contains("replay color matrix"), "{error}");
    assert!(!rejected.exists());
}

#[test]
fn stacked_source_zero_copy_single_stream_matches_unpacked_stitch() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::geometry::RenderPose;
    use reco_core::projection::CameraRig;
    use reco_core::render::planes::Yuv420pPlanes;
    use reco_core::render::viewport::ViewportSize;
    use reco_core::source::{FrameSet, FrameSource};
    use reco_core::stitch::CpuExecutor;
    use reco_io::stacked_video::replay::ReplayRecordingSource;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("zero_copy.mkv");
    let rejected_replay = dir.path().join("packed_replay_rejected.mkv");
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).unwrap();

    let mut writer = StackedEncoder::new(layout, &path, encoder_config(Container::Mkv)).unwrap();
    writer
        .push_all(&[&synthetic_tile(0, 0), &synthetic_tile(0, 1)])
        .unwrap();
    writer.finish().unwrap();

    // Wrapping an already-packed StackedSource inside ReplayRecordingSource must fail fast.
    let packed_for_replay = StackedSource::open(layout, &path).unwrap();
    assert!(
        ReplayRecordingSource::wrap(
            Box::new(packed_for_replay),
            &rejected_replay,
            encoder_config(Container::Mkv),
        )
        .is_err(),
        "already-packed StackedSource must not be re-packed by ReplayRecordingSource"
    );

    let mut packed_src = StackedSource::open(layout, &path).unwrap();
    let packed_info = packed_src.info();
    assert!(packed_info.layout.is_packed());
    assert_eq!(packed_info.stream_count(), 1);
    assert_eq!(packed_info.camera_count(), 2);

    let packed_frame = packed_src.next_frame().unwrap().expect("packed frame");
    let FrameSet::Yuv420p(ref packed_streams) = packed_frame.images else {
        panic!("expected Yuv420p packed frame");
    };
    assert_eq!(packed_streams.len(), 1);
    assert_eq!(packed_streams[0].size, (TILE_W, TILE_H * 2));

    let mut unpacked_src = UnpackedReplaySource::new(StackedSource::open(layout, &path).unwrap());
    let unpacked_info = unpacked_src.info();
    assert!(!unpacked_info.layout.is_packed());
    assert_eq!(unpacked_info.stream_count(), 2);
    let unpacked_frame = unpacked_src.next_frame().unwrap().expect("unpacked frame");
    let FrameSet::Yuv420p(ref unpacked_streams) = unpacked_frame.images else {
        panic!("expected Yuv420p unpacked frame");
    };

    let lens = Lens {
        width: TILE_W,
        height: TILE_H,
        fx: 160.0,
        fy: 160.0,
        cx: TILE_W as f64 / 2.0,
        cy: TILE_H as f64 / 2.0,
        distortion: [0.0; 4],
        correction: 1.0,
    };
    let rig = CameraRig::dual_yaw(60.0_f64.to_radians(), 4.0_f32.to_radians());
    let cal = Calibration::new(vec![lens.clone(), lens], rig, Framing::default());
    let vp = ViewportSize {
        width: 160,
        height: 90,
    };
    let pose = RenderPose {
        yaw: 0.0,
        pitch: 0.0,
        fov_degrees: 90.0,
    };
    let packed_exec = CpuExecutor::new(cal.clone(), vp.clone(), packed_info.layout, false)
        .expect("packed CpuExecutor");
    let unpacked_exec =
        CpuExecutor::new(cal, vp, unpacked_info.layout, false).expect("unpacked CpuExecutor");

    let packed_planes: Vec<Yuv420pPlanes<'_>> = packed_streams
        .iter()
        .map(|s| Yuv420pPlanes {
            y: &s.y,
            u: &s.u,
            v: &s.v,
        })
        .collect();
    let unpacked_planes: Vec<Yuv420pPlanes<'_>> = unpacked_streams
        .iter()
        .map(|s| Yuv420pPlanes {
            y: &s.y,
            u: &s.u,
            v: &s.v,
        })
        .collect();

    let out_packed = packed_exec.stitch_yuv(&packed_planes, pose).unwrap();
    let out_unpacked = unpacked_exec.stitch_yuv(&unpacked_planes, pose).unwrap();
    assert_eq!(out_packed.len(), out_unpacked.len());
    let max_diff = out_packed
        .iter()
        .zip(out_unpacked.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_diff, 0,
        "zero-copy packed StackedSource stitch must match unpacked separate-stream stitch"
    );
}

/// Synthetic tile: fills planes with per-frame/per-tile constant
/// values so we can recover the written index after decode even
/// after H.264 lossy compression rounds off.
fn synthetic_tile(frame_idx: usize, tile_idx: usize) -> Yuv420pFrame {
    let y_val = 64u8.wrapping_add((frame_idx as u8) % 128);
    let u_val = if tile_idx == 0 { 96u8 } else { 160u8 };
    let v_val = if tile_idx == 0 { 160u8 } else { 96u8 };
    let yw = TILE_W as usize;
    let yh = TILE_H as usize;
    let uvw = yw / 2;
    let uvh = yh / 2;
    Yuv420pFrame {
        y: vec![y_val; yw * yh],
        u: vec![u_val; uvw * uvh],
        v: vec![v_val; uvw * uvh],
        width: TILE_W,
        height: TILE_H,
        timestamp_us: (frame_idx as i64) * 33_333,
    }
}

fn mean(bytes: &[u8]) -> f64 {
    let sum: u64 = bytes.iter().map(|b| *b as u64).sum();
    sum as f64 / bytes.len() as f64
}

/// In-memory pack -> unpack round trip. Validates the pure
/// primitives are byte-perfect without going through ffmpeg. The
/// encoder tests below add lossy H.264 on top of this.
#[test]
fn pack_unpack_is_byte_perfect() {
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).expect("even dims");
    let left = synthetic_tile(7, 0);
    let right = synthetic_tile(7, 1);
    let packed = pack_yuv420p(&layout, &[Some(&left), Some(&right)]).expect("pack");
    let tiles = unpack_yuv420p(&layout, &packed).expect("unpack");
    assert_eq!(tiles.len(), 2);
    assert_eq!(tiles[0].y, left.y);
    assert_eq!(tiles[0].u, left.u);
    assert_eq!(tiles[0].v, left.v);
    assert_eq!(tiles[1].y, right.y);
    assert_eq!(tiles[1].u, right.u);
    assert_eq!(tiles[1].v, right.v);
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

/// Encode N frames to a fragmented MP4, then decode the whole file
/// and verify we recover the left/right chroma distinction for each
/// frame. End-to-end sanity: pack -> encode -> decode -> unpack.
#[test]
fn roundtrip_fmp4_recovers_tiles() {
    roundtrip_recovers_tiles(Container::Mp4Fragmented, "stacked.mp4");
}

#[test]
fn roundtrip_matroska_recovers_tiles() {
    roundtrip_recovers_tiles(Container::Mkv, "stacked.mkv");
}

fn roundtrip_recovers_tiles(container: Container, filename: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(filename);
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).expect("even dims");

    let mut enc = StackedEncoder::new(layout, &path, encoder_config(container)).expect("open");
    for i in 0..N_FRAMES {
        let l = synthetic_tile(i, 0);
        let r = synthetic_tile(i, 1);
        enc.push(&[Some(&l), Some(&r)]).expect("push");
    }
    enc.finish().expect("finish");
    drop(enc);

    let mut src = StackedSource::open(layout, &path).expect("open source");
    let mut decoded = 0usize;
    while let Some(tiles) = src.next_tuple().expect("decode") {
        assert_eq!(tiles.len(), 2);
        // H.264 4:2:0 lossy, but a flat chroma plane should survive
        // well enough that `left` stays distinctly "redder" (high V,
        // low U) and `right` stays distinctly "bluer" (low V, high U)
        // relative to each other. Tolerance is generous to accommodate
        // x264's chroma rounding.
        let lu = mean(&tiles[0].u);
        let lv = mean(&tiles[0].v);
        let ru = mean(&tiles[1].u);
        let rv = mean(&tiles[1].v);
        assert!(
            lv > lu,
            "frame {decoded}: left tile should read V>U, got V={lv:.1} U={lu:.1}"
        );
        assert!(
            ru > rv,
            "frame {decoded}: right tile should read U>V, got U={ru:.1} V={rv:.1}"
        );
        decoded += 1;
    }
    assert_eq!(decoded, N_FRAMES, "all frames should round-trip");
}

/// Explicit flush publishes decodable packets before the writer finishes.
#[test]
fn matroska_reader_sees_partial_writes() {
    reader_sees_partial_writes(Container::Mkv, "stacked.mkv");
}

#[test]
fn fmp4_reader_sees_partial_writes() {
    reader_sees_partial_writes(Container::Mp4Fragmented, "stacked.mp4");
}

fn reader_sees_partial_writes(container: Container, filename: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(filename);
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).expect("even dims");

    let mut enc = StackedEncoder::new(layout, &path, encoder_config(container)).expect("open");

    // Flush both muxer and I/O buffers without closing the writer.
    for i in 0..(N_FRAMES / 2) {
        let l = synthetic_tile(i, 0);
        let r = synthetic_tile(i, 1);
        enc.push(&[Some(&l), Some(&r)]).expect("push");
    }
    enc.flush().expect("flush");

    // Reader opens with a separate file handle while the writer
    // holds its own. No file locks, no mmap; the OS lets both
    // coexist.
    let mut src = StackedSource::open(layout, &path)
        .expect("reader should open while writer is still running");

    // Drain the packets published so far.
    let mut seen = 0usize;
    while let Some(tiles) = src.next_tuple().expect("decode") {
        assert_eq!(tiles.len(), 2);
        assert!(tiles[0].y[0].abs_diff(synthetic_tile(seen, 0).y[0]) <= 4);
        assert!(tiles[0].u[0].abs_diff(96) <= 4);
        assert!(tiles[1].u[0].abs_diff(160) <= 4);
        seen += 1;
    }
    assert!(seen > 0, "reader should see at least one flushed cluster");

    // Drop the reader's handle before finalizing. Matroska doesn't
    // need this for correctness, but it mirrors the real replay
    // consumer pattern where the reader closes when the user
    // stops scrubbing.
    drop(src);

    // Writer keeps pushing and finalizes cleanly afterwards.
    for i in (N_FRAMES / 2)..N_FRAMES {
        let l = synthetic_tile(i, 0);
        let r = synthetic_tile(i, 1);
        enc.push(&[Some(&l), Some(&r)]).expect("push");
    }
    enc.finish().expect("writer finishes after read");
    enc.flush().expect("flush after finish is harmless");
    drop(enc);

    // Final file has all frames.
    let mut final_src = StackedSource::open(layout, &path).expect("reopen final");
    let mut total = 0usize;
    while final_src.next_tuple().expect("decode").is_some() {
        total += 1;
    }
    assert_eq!(total, N_FRAMES, "final file should hold all pushed frames");
}

/// Push-API recorder: verifies
/// `SessionStackedRecorder` accepts `Yuv420pPlanes<'_>` feeds and
/// produces a replayable stacked-video file.
///
/// This is the key correctness test for the push-side recorder:
/// consumers call `record_yuv` per submit, `finish` at session end,
/// and the output file must be openable by `StackedSource` with all
/// pushed frames recoverable.
#[test]
fn session_recorder_records_planes() {
    use reco_core::render::planes::Yuv420pPlanes;

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("session_replay.mkv");
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).expect("even dims");

    let mut rec = reco_io::stacked_video::replay::SessionStackedRecorder::open(
        &path,
        encoder_config(Container::Mkv),
        TILE_W,
        TILE_H,
    )
    .expect("open session recorder");

    for i in 0..N_FRAMES {
        let l = synthetic_tile(i, 0);
        let r = synthetic_tile(i, 1);
        let left = Yuv420pPlanes {
            y: &l.y,
            u: &l.u,
            v: &l.v,
        };
        let right = Yuv420pPlanes {
            y: &r.y,
            u: &r.u,
            v: &r.v,
        };
        rec.record_yuv(&left, &right, TILE_W, TILE_H);
    }
    rec.finish();
    drop(rec);

    // Readback: open the recorded file as a StackedSource and
    // verify we get every frame back.
    let mut src = StackedSource::open(layout, &path).expect("open recorded file");
    let mut count = 0usize;
    while src.next_tuple().expect("decode").is_some() {
        count += 1;
    }
    assert_eq!(
        count, N_FRAMES,
        "session recorder should produce a fully round-trippable file"
    );
}

/// Plain MP4 (moov-at-end) cannot be opened until the writer
/// finishes. This is the negative case that motivates the fMP4
/// default - it documents why "just use MP4" is wrong for replay.
#[test]
fn plain_mp4_reader_cannot_open_mid_write() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("stacked.mp4");
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).expect("even dims");

    let mut enc = StackedEncoder::new(layout, &path, encoder_config(Container::Mp4)).expect("open");
    for i in 0..N_FRAMES {
        let l = synthetic_tile(i, 0);
        let r = synthetic_tile(i, 1);
        enc.push(&[Some(&l), Some(&r)]).expect("push");
    }

    // Plain MP4: the moov atom is written at finish, so a reader
    // opened before finish sees no seekable structure and
    // StackedSource::open fails.
    let open_result = StackedSource::open(layout, &path);
    assert!(
        open_result.is_err(),
        "plain MP4 should not be openable before writer finishes"
    );

    enc.finish().expect("finish");

    // After finish, the file is readable.
    let mut src = StackedSource::open(layout, &path).expect("open after finish");
    let mut count = 0;
    while src.next_tuple().expect("decode").is_some() {
        count += 1;
    }
    assert_eq!(count, N_FRAMES);
}

#[test]
fn stacked_source_supports_nonblocking_playback_and_exact_frame_seek() {
    use reco_core::source::{FrameSet, FrameSource};
    use std::time::{Duration, Instant};

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("gop30_10fps.mp4");
    let layout = GridLayout::vstack(TILE_W, TILE_H, 2).expect("even dims");
    let total_frames = 45usize;

    // Encode 45 frames at 10 fps with GOP 30 so keyframes land at frames 0 and 30.
    // Each frame index `i` gets a unique constant luma `32 + 4 * i` to distinguish exact frames.
    let mut cfg = encoder_config(Container::Mp4);
    cfg.inner.gop_size = Some(30);
    cfg.fps = Some((10, 1));
    let mut enc = StackedEncoder::new(layout, &path, cfg).expect("open encoder");
    for i in 0..total_frames {
        let y_val = (32 + 4 * i) as u8;
        let yw = TILE_W as usize;
        let yh = TILE_H as usize;
        let uv_len = (yw / 2) * (yh / 2);
        let tile = Yuv420pFrame {
            y: vec![y_val; yw * yh],
            u: vec![128; uv_len],
            v: vec![128; uv_len],
            width: TILE_W,
            height: TILE_H,
            timestamp_us: (i as i64) * 100_000,
        };
        enc.push_all(&[&tile, &tile]).expect("push");
    }
    enc.finish().expect("finish");
    drop(enc);

    // 1. Non-blocking interactive playback (`try_next_frame` + `is_exhausted`).
    let mut src = StackedSource::open_grid(2, 1, 2, &path, true).expect("open_grid");
    src.start_decoding();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut polled_lumas = Vec::new();
    while !src.is_exhausted() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for non-blocking stacked frames (got {})",
            polled_lumas.len()
        );
        match src.try_next_frame().expect("try_next_frame must succeed") {
            Some(frame) => {
                let FrameSet::Yuv420p(streams) = frame.images else {
                    panic!("expected host Yuv420p");
                };
                polled_lumas.push(mean(&streams[0].y));
            }
            None => std::thread::sleep(Duration::from_millis(2)),
        }
    }
    assert!(src.is_exhausted(), "source must report exhaustion at EOF");
    assert!(src.try_next_frame().unwrap().is_none());
    assert_eq!(polled_lumas.len(), total_frames);
    for (idx, got) in polled_lumas.iter().enumerate() {
        let expected = (32 + 4 * idx) as f64;
        assert!(
            (got - expected).abs() <= 2.5,
            "non-blocking frame {idx}: expected luma {expected}, got {got:.2}"
        );
    }

    // 2. Exact frame seeking across a GOP-30 stream (must land on 5, 17, 35 - NOT 0, 0, 30).
    for target in [5u64, 17, 35, 17, 5, 0] {
        src.seek(target).expect("seek must succeed");
        let frame = src
            .next_frame()
            .expect("read after seek")
            .expect("frame at sought index");
        let FrameSet::Yuv420p(streams) = frame.images else {
            panic!("expected host Yuv420p");
        };
        let got = mean(&streams[0].y);
        let expected = (32 + 4 * target) as f64;
        assert!(
            (got - expected).abs() <= 2.5,
            "seek({target}): expected exact frame luma {expected}, got {got:.2} (landed on wrong frame)"
        );
    }
}
