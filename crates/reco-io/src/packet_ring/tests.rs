use reco_core::calibration::FrameSync;

use super::*;

#[test]
fn packet_ring_evicts_consumed_entries_and_tracks_exact_bytes() {
    let mut ring = PacketRing::<u64>::new();
    for i in 0..10u64 {
        ring.push_packet(0, i, (i as usize + 1) * 100, Some(i));
    }
    assert_eq!(ring.retained_bytes(), 5_500);
    assert_eq!(ring.len(), 10);

    // Analysis reads 4 packets ahead: nothing evicted yet.
    for i in 0..4u64 {
        let item = ring
            .next(CursorRole::Analysis, |p| Ok::<_, ()>(*p))
            .unwrap()
            .unwrap();
        assert_eq!(
            item,
            RingItem::Packet {
                segment: 0,
                packet: i,
                bytes: (i as usize + 1) * 100,
                indexed_local: Some(i),
            }
        );
    }
    assert_eq!(ring.retained_bytes(), 5_500);
    assert_eq!(ring.len(), 10);

    // Render consumes 3 packets: front 3 entries evicted immediately.
    for i in 0..3u64 {
        let item = ring
            .next(CursorRole::Render, |p| Ok::<_, ()>(*p))
            .unwrap()
            .unwrap();
        assert_eq!(
            item,
            RingItem::Packet {
                segment: 0,
                packet: i,
                bytes: (i as usize + 1) * 100,
                indexed_local: Some(i),
            }
        );
    }
    assert_eq!(ring.len(), 7);
    assert_eq!(ring.retained_bytes(), 5_500 - 600);

    // Drain both cursors across a segment boundary.
    ring.push_segment_end(0);
    ring.push_packet(1, 99, 777, Some(0));
    while ring
        .next(CursorRole::Analysis, |p| Ok::<_, ()>(*p))
        .unwrap()
        .is_some()
    {}
    let mut render_items = Vec::new();
    while let Some(item) = ring.next(CursorRole::Render, |p| Ok::<_, ()>(*p)).unwrap() {
        render_items.push(item);
    }
    assert_eq!(ring.len(), 0);
    assert_eq!(ring.retained_bytes(), 0);
    assert_eq!(ring.peak_bytes(), 5_677);
    assert!(matches!(
        render_items.last(),
        Some(RingItem::Packet {
            segment: 1,
            packet: 99,
            bytes: 777,
            indexed_local: Some(0),
        })
    ));
}

#[test]
fn plan_ring_sparse_skip_handles_gop_boundaries_segment_tails_and_drift() {
    let kfs = [(0, 0), (30, 30), (60, 60)];
    // Due at 30: frames 1..29 skip straight to keyframe 30.
    assert_eq!(plan_ring_sparse_skip(Some(90), &kfs, 0, 1, 30), Some(30));
    assert_eq!(plan_ring_sparse_skip(Some(90), &kfs, 0, 29, 30), Some(30));
    // Already at keyframe 30: must decode.
    assert_eq!(plan_ring_sparse_skip(Some(90), &kfs, 0, 30, 30), None);
    // Unaligned due at 35: frames 1..29 skip to keyframe 30, then 30..35 decode densely.
    assert_eq!(plan_ring_sparse_skip(Some(90), &kfs, 0, 1, 35), Some(30));
    assert_eq!(plan_ring_sparse_skip(Some(90), &kfs, 0, 30, 35), None);
    assert_eq!(plan_ring_sparse_skip(Some(90), &kfs, 0, 31, 35), None);
    // Past last due frame in segment (next_due >= seg_end): skip to seg_end.
    assert_eq!(
        plan_ring_sparse_skip(Some(90), &kfs, 100, 161, 195),
        Some(190)
    );
    // Unindexed segment never skips.
    assert_eq!(plan_ring_sparse_skip(None, &kfs, 0, 1, 30), None);
}

#[test]
fn shared_packet_try_clone_shares_payload_buffer_without_copying() {
    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("pkt.mp4");
    let cfg = crate::ffmpeg::encoder::EncoderConfig {
        software_only: true,
        codec: Some(crate::output::Codec::H264),
        preset: Some("ultrafast".into()),
        gop_size: Some(4),
        ..Default::default()
    };
    let mut enc = crate::ffmpeg::encoder::VideoEncoder::new(
        &clip,
        64,
        64,
        ffmpeg_next::Rational(30, 1),
        &cfg,
    )
    .unwrap();
    let pixels = vec![128u8; 64 * 64 * 3 / 2];
    for _ in 0..8 {
        enc.write_nv12_frame(&pixels, None).unwrap();
    }
    enc.finish().unwrap();

    let (mut demux, _) = PacketDemuxer::open(&clip).unwrap();
    let (first, _) = demux.next_packet().unwrap().expect("first packet");
    assert!(first.is_key());
    assert!(first.memory_bytes() > std::mem::size_of::<ffmpeg_next::ffi::AVPacket>());
    let cloned = first.try_clone().unwrap();
    assert_eq!(
        first.data_ptr(),
        cloned.data_ptr(),
        "SharedPacket::try_clone must share AVBufferRef without payload memcpy"
    );
}

#[test]
fn packet_ring_randomized_state_machine_invariants() {
    // Deterministic LCG fuzz over 2,000 random push / segment-end / analysis / render steps.
    let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next_rand = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed >> 32
    };

    let mut ring = PacketRing::<u64>::new();
    let mut oracle: Vec<RingItem<u64>> = Vec::new();
    let mut analysis_out: Vec<RingItem<u64>> = Vec::new();
    let mut render_out: Vec<RingItem<u64>> = Vec::new();
    let mut next_pkt_id = 0u64;
    let mut current_seg = 0usize;

    for _ in 0..2_000 {
        let op = next_rand() % 10;
        match op {
            0..=3 => {
                let bytes = ((next_rand() % 4096) as usize) + 1;
                ring.push_packet(current_seg, next_pkt_id, bytes, Some(next_pkt_id));
                oracle.push(RingItem::Packet {
                    segment: current_seg,
                    packet: next_pkt_id,
                    bytes,
                    indexed_local: Some(next_pkt_id),
                });
                next_pkt_id += 1;
            }
            4 => {
                ring.push_segment_end(current_seg);
                oracle.push(RingItem::SegmentEnd {
                    segment: current_seg,
                });
                current_seg += 1;
            }
            5..=7 => {
                if let Some(item) = ring
                    .next(CursorRole::Analysis, |p| Ok::<_, ()>(*p))
                    .unwrap()
                {
                    analysis_out.push(item);
                }
            }
            _ => {
                if let Some(item) = ring.next(CursorRole::Render, |p| Ok::<_, ()>(*p)).unwrap() {
                    render_out.push(item);
                }
            }
        }
        let min_c = (analysis_out.len() as u64).min(render_out.len() as u64);
        let expected_len = oracle.len() - min_c as usize;
        let expected_bytes: usize = oracle[min_c as usize..].iter().map(RingItem::bytes).sum();
        assert_eq!(ring.len(), expected_len);
        assert_eq!(ring.retained_bytes(), expected_bytes);
    }

    while let Some(item) = ring
        .next(CursorRole::Analysis, |p| Ok::<_, ()>(*p))
        .unwrap()
    {
        analysis_out.push(item);
    }
    while let Some(item) = ring.next(CursorRole::Render, |p| Ok::<_, ()>(*p)).unwrap() {
        render_out.push(item);
    }
    assert_eq!(ring.len(), 0);
    assert_eq!(ring.retained_bytes(), 0);
    assert_eq!(analysis_out, oracle);
    assert_eq!(render_out, oracle);
}

#[test]
fn file_source_packet_ring_matches_single_cursor_across_segments_sync_and_bframes() {
    let dir = tempfile::tempdir().unwrap();
    let make_clip = |name: &str, codec: crate::output::Codec, base_luma: u8, frames: usize| {
        let path = dir.path().join(name);
        let cfg = crate::ffmpeg::encoder::EncoderConfig {
            software_only: true,
            codec: Some(codec),
            preset: Some("ultrafast".into()),
            gop_size: Some(6),
            ..Default::default()
        };
        let mut enc = crate::ffmpeg::encoder::VideoEncoder::new(
            &path,
            64,
            64,
            ffmpeg_next::Rational(30, 1),
            &cfg,
        )
        .unwrap();
        for i in 0..frames {
            let mut nv12 = vec![128u8; 64 * 64 * 3 / 2];
            let y = base_luma.wrapping_add((i as u8).wrapping_mul(7));
            nv12[..64 * 64].fill(y);
            enc.write_nv12_frame(&nv12, None).unwrap();
        }
        enc.finish().unwrap();
        path
    };

    // 2-segment stereo chain (mixed H.264 + HEVC for B-frames & segment rollover) + sync offset.
    let l0 = make_clip("l0.mp4", crate::output::Codec::H264, 40, 12);
    let l1 = make_clip("l1.mp4", crate::output::Codec::HEVC, 120, 12);
    let r0 = make_clip("r0.mp4", crate::output::Codec::H264, 60, 12);
    let r1 = make_clip("r1.mp4", crate::output::Codec::HEVC, 140, 12);

    let sync = FrameSync::from_frames(2, (30, 1), 0.0).unwrap();
    let open_src = || {
        use reco_core::source::FrameSource as _;
        let mut src = crate::FileSource::open_host(
            &[
                FileInput::from_segments(vec![l0.clone(), l1.clone()]).unwrap(),
                FileInput::from_segments(vec![r0.clone(), r1.clone()]).unwrap(),
            ],
            sync,
            true,
        )
        .unwrap();
        src.seek_exact(4).unwrap();
        src
    };

    let extract_luma = |frame: &SourceFrame| -> (u8, u8) {
        match &frame.images {
            FrameSet::Yuv420p(cams) => (cams[0].y[0], cams[1].y[0]),
            FrameSet::Nv12(cams) => (cams[0].y_plane()[0], cams[1].y_plane()[0]),
            _ => panic!("unexpected frame set variant"),
        }
    };

    use reco_core::source::FrameSource as _;

    // Baseline single-cursor sequential read from frame 4.
    let mut baseline = open_src();
    let mut expected = Vec::new();
    while let Some(f) = baseline.next_frame().unwrap() {
        expected.push(extract_luma(&f));
    }
    assert!(
        expected.len() >= 16,
        "expected chained frames across both segments"
    );

    // Dual-cursor packet ring with analysis stride = 3 leading by 5 frames.
    let mut ringed = open_src();
    ringed.set_analysis_stride(3);
    ringed.enable_packet_ring(16 * 1024 * 1024).unwrap();
    let mut analysis_due = Vec::new();
    let mut rendered = Vec::new();
    let mut a_eof = false;
    let mut pending = 0usize;
    while !a_eof || pending > 0 {
        if !a_eof && pending < 5 {
            match ringed.next_analysis_frame().unwrap() {
                Some(AnalysisFrame::Frame(f)) => {
                    analysis_due.push((analysis_due.len() * 3, extract_luma(&f)));
                    pending += 1;
                }
                Some(AnalysisFrame::Skipped { .. }) => {
                    pending += 1;
                }
                None => a_eof = true,
            }
        } else {
            let f = ringed
                .next_frame()
                .unwrap()
                .expect("render cursor must match analysis count");
            rendered.push(extract_luma(&f));
            pending -= 1;
        }
    }
    ringed.disable_packet_ring();

    assert_eq!(
        rendered, expected,
        "packet-ring render output must match baseline"
    );
    for (idx, luma) in analysis_due {
        assert_eq!(
            luma, expected[idx],
            "packet-ring due analysis frame {idx} must match baseline"
        );
    }

    // Verify preroll into segment 2 evicts prerolled packets in lockstep (O(1) RAM)
    // and mixing next_frame/try_next_frame/start_decoding/disable preserves exact order.
    let mut preroll_src = crate::FileSource::open_host(
        &[
            FileInput::from_segments(vec![l0.clone(), l1.clone()]).unwrap(),
            FileInput::from_segments(vec![r0.clone(), r1.clone()]).unwrap(),
        ],
        sync,
        true,
    )
    .unwrap();
    preroll_src.seek_exact(14).unwrap();
    preroll_src.enable_packet_ring(16 * 1024 * 1024).unwrap();
    preroll_src.start_decoding();
    let f0 = preroll_src.next_frame().unwrap().expect("frame 0");
    let f1 = preroll_src.try_next_frame().unwrap().expect("frame 1");
    preroll_src.disable_packet_ring();
    let f2 = preroll_src.next_frame().unwrap().expect("frame 2");
    assert_eq!(
        [extract_luma(&f0), extract_luma(&f1), extract_luma(&f2)],
        [expected[10], expected[11], expected[12]],
        "mixing next_frame, try_next_frame, start_decoding, and disable must preserve exact frame order"
    );
}

#[test]
fn packet_ring_sparse_analysis_skips_gop_tails_and_matches_dense_oracle() {
    use crate::file_source::tests::{decode_index, write_indexed};
    use reco_core::source::FrameSource as _;

    let dir = tempfile::tempdir().unwrap();
    let make_closed_gop = |name: &str, frames: usize, offset: usize| {
        let path = dir.path().join(name);
        write_indexed(
            &path,
            "libx264",
            frames,
            15,
            0,
            &[
                ("preset", "ultrafast"),
                ("crf", "14"),
                (
                    "x264-params",
                    "keyint=15:min-keyint=15:scenecut=0:bframes=0",
                ),
            ],
            &[],
            (1, 30),
            (30, 1),
            |i| i as i64,
            offset,
        );
        path
    };

    // 1) Aligned 2-segment stereo chain (45 + 45 = 90 frames/cam, keyint=15, bframes=0):
    //    verifies >90% analysis decode reduction across segments, unaligned stride, drift, and offset start.
    // 2) 31 + 45 chain (seg 0 ends on a 1-frame keyframe GOP at frame 30):
    //    verifies `SegmentEnd` landing after a sparse skip preserves exact multi-segment parity.
    let l0 = make_closed_gop("l0.mp4", 45, 0);
    let l1 = make_closed_gop("l1.mp4", 45, 45);
    let r0 = make_closed_gop("r0.mp4", 45, 100);
    let r1 = make_closed_gop("r1.mp4", 45, 145);
    let l0_31 = make_closed_gop("l0_31.mp4", 31, 0);
    let r0_31 = make_closed_gop("r0_31.mp4", 31, 100);

    let aligned_inputs = [
        FileInput::from_segments(vec![l0, l1.clone()]).unwrap(),
        FileInput::from_segments(vec![r0, r1.clone()]).unwrap(),
    ];
    let edge_inputs = [
        FileInput::from_segments(vec![l0_31, l1]).unwrap(),
        FileInput::from_segments(vec![r0_31, r1]).unwrap(),
    ];

    for (inputs, sync, stride, start, max_expected_decoded) in [
        (&aligned_inputs, FrameSync::ZERO, 15usize, 0u64, 196u64), // render=180 + analysis=12 (vs 360 dense)
        (&aligned_inputs, FrameSync::ZERO, 10usize, 0u64, 300u64), // unaligned skips GOP tails
        (
            &aligned_inputs,
            FrameSync::from_frames(2, (30, 1), 7500.0).unwrap(),
            15usize,
            0u64,
            215u64,
        ),
        (&aligned_inputs, FrameSync::ZERO, 15usize, 5u64, 256u64), // render=180 + analysis=72
        (&edge_inputs, FrameSync::ZERO, 15usize, 0u64, 252u64), // seg0: 3/31 decoded, seg1: +14 offset
    ] {
        let mut baseline = crate::FileSource::open_host(inputs, sync, true).unwrap();
        baseline.seek_exact(start).unwrap();
        let mut expected = Vec::new();
        while let Some(f) = baseline.next_frame().unwrap() {
            expected.push((decode_index(&f, 0), decode_index(&f, 1)));
        }

        let mut ringed = crate::FileSource::open_host(inputs, sync, true).unwrap();
        ringed.seek_exact(start).unwrap();
        ringed.set_analysis_stride(stride);
        ringed.enable_packet_ring(16 * 1024 * 1024).unwrap();
        let mut analysis_due = Vec::new();
        let mut rendered = Vec::new();
        let mut a_eof = false;
        let mut pending = 0usize;
        while !a_eof || pending > 0 {
            if !a_eof && pending < 20 {
                match ringed.next_analysis_frame().unwrap() {
                    Some(AnalysisFrame::Frame(f)) => {
                        analysis_due.push((
                            analysis_due.len() * stride,
                            (decode_index(&f, 0), decode_index(&f, 1)),
                        ));
                        pending += 1;
                    }
                    Some(AnalysisFrame::Skipped { .. }) => pending += 1,
                    None => a_eof = true,
                }
            } else {
                let f = ringed
                    .next_frame()
                    .unwrap()
                    .expect("render cursor must match analysis count");
                rendered.push((decode_index(&f, 0), decode_index(&f, 1)));
                pending -= 1;
            }
        }
        let decoded_total = ringed.upstream_stats().unwrap().frames_decoded;
        ringed.disable_packet_ring();

        assert_eq!(
            rendered, expected,
            "sparse packet-ring render must match dense oracle (stride={stride}, start={start})"
        );
        for (idx, pair) in analysis_due {
            assert_eq!(
                pair, expected[idx],
                "sparse packet-ring due analysis frame {idx} must match dense oracle (stride={stride}, start={start})"
            );
        }
        assert!(
            decoded_total <= max_expected_decoded,
            "expected sparse packet-ring analysis to skip non-due GOP tails: decoded={decoded_total}, cap={max_expected_decoded} (stride={stride}, start={start})"
        );
    }
}

#[test]
fn packet_ring_indexed_startup_rejects_intra_refresh_pts_shift_in_mono_and_stereo() {
    use crate::file_source::tests::{decode_index, write_indexed};
    use reco_core::source::FrameSource as _;

    let dir = tempfile::tempdir().unwrap();
    let make_intra_refresh = |name: &str, index_offset: usize| {
        let path = dir.path().join(name);
        write_indexed(
            &path,
            "libx264",
            90,
            15,
            0,
            &[
                ("preset", "ultrafast"),
                ("crf", "14"),
                (
                    "x264-params",
                    "intra-refresh=1:keyint=15:scenecut=0:bframes=0:ref=1",
                ),
            ],
            &[],
            (1, 30),
            (30, 1),
            |i| i as i64,
            index_offset,
        );
        path
    };

    let left = make_intra_refresh("intra_left.mp4", 0);
    let right = make_intra_refresh("intra_right.mp4", 100);

    // Sanity: `try_seek_indexed_keyframe(15)` succeeds at packet level on intra-refresh
    // (packet DTS matches), proving startup picture PTS verification is what catches the shift.
    let (mut probe_demux, _) = PacketDemuxer::open(&left).unwrap();
    assert!(
        probe_demux.try_seek_indexed_keyframe(15).unwrap().is_some(),
        "intra-refresh fixture must exercise indexed keyframe startup path"
    );

    let verify_case = |inputs: &[FileInput],
                       sync: FrameSync,
                       start: u64,
                       stride: usize,
                       expected_len: usize| {
        let mut baseline = crate::FileSource::open_host(inputs, sync, true).unwrap();
        baseline.seek_exact(start).unwrap();
        let mut expected = Vec::new();
        while let Some(f) = baseline.next_frame().unwrap() {
            let row: Vec<usize> = (0..inputs.len()).map(|c| decode_index(&f, c)).collect();
            expected.push(row);
        }
        assert_eq!(expected.len(), expected_len);

        let mut ringed = crate::FileSource::open_host(inputs, sync, true).unwrap();
        ringed.seek_exact(start).unwrap();
        ringed.set_analysis_stride(stride);
        ringed.enable_packet_ring(16 * 1024 * 1024).unwrap();
        let mut analysis_due = Vec::new();
        let mut rendered = Vec::new();
        let mut a_eof = false;
        let mut pending = 0usize;
        while !a_eof || pending > 0 {
            if !a_eof && pending < 6 {
                match ringed.next_analysis_frame().unwrap() {
                    Some(AnalysisFrame::Frame(f)) => {
                        let row: Vec<usize> =
                            (0..inputs.len()).map(|c| decode_index(&f, c)).collect();
                        analysis_due.push((analysis_due.len() * stride, row));
                        pending += 1;
                    }
                    Some(AnalysisFrame::Skipped { .. }) => pending += 1,
                    None => a_eof = true,
                }
            } else {
                let f = ringed
                    .next_frame()
                    .unwrap()
                    .expect("render cursor must match analysis count");
                let row: Vec<usize> = (0..inputs.len()).map(|c| decode_index(&f, c)).collect();
                rendered.push(row);
                pending -= 1;
            }
        }
        ringed.disable_packet_ring();
        assert_eq!(
            rendered, expected,
            "packet-ring render frames must match dense baseline on intra-refresh"
        );
        for (idx, row) in analysis_due {
            assert_eq!(
                row, expected[idx],
                "packet-ring due analysis frame {idx} must match dense baseline on intra-refresh"
            );
        }
    };

    // 1. Mono nonzero start at frame 15 (75 remaining frames: 15..90).
    verify_case(
        &[FileInput::single(left.clone())],
        FrameSync::ZERO,
        15,
        5,
        75,
    );

    // 2. Stereo at start=0 with sync_offset=+15 frames so only camera 1 triggers indexed startup.
    verify_case(
        &[FileInput::single(left.clone()), FileInput::single(right)],
        FrameSync::from_frames(15, (30, 1), 0.0).unwrap(),
        0,
        5,
        75,
    );

    // 3. Mono start=0 with stride=15 triggers mid-stream sparse keyframe skip on intra-refresh
    //    and must recover cleanly to exact dense parity across all 90 frames.
    verify_case(
        &[FileInput::single(left.clone())],
        FrameSync::ZERO,
        0,
        15,
        90,
    );

    // 4. Cancelled indexed startup followed by clearing `interrupted` and resuming directly
    //    on FileSource must still run landing verification and deliver frame 15 (never 17).
    let flag = Arc::new(AtomicBool::new(true));
    let mut cancelled =
        crate::FileSource::open_host(&[FileInput::single(left.clone())], FrameSync::ZERO, true)
            .unwrap();
    cancelled.set_interrupted(Arc::clone(&flag));
    cancelled.seek_exact(15).unwrap();
    cancelled.enable_packet_ring(16 * 1024 * 1024).unwrap();
    // Clear cancellation and resume directly without tearing down the ring.
    flag.store(false, Ordering::SeqCst);
    let a0 = match cancelled.next_analysis_frame().unwrap() {
        Some(AnalysisFrame::Frame(f)) => decode_index(&f, 0),
        _ => panic!("expected analysis frame 15 after resume"),
    };
    let r0 = decode_index(
        &cancelled
            .next_frame()
            .unwrap()
            .expect("render frame 15 after resume"),
        0,
    );
    assert_eq!(
        (a0, r0),
        (15, 15),
        "resuming after cancelled indexed startup must verify landing and return frame 15"
    );
    cancelled.disable_packet_ring();
}

#[test]
fn packet_ring_bounds_memory_across_midstream_segment_discard_run() {
    use crate::file_source::tests::{decode_index, write_indexed};
    use reco_core::source::FrameSource as _;

    let dir = tempfile::tempdir().unwrap();
    let seg1 = dir.path().join("seg1.mp4");
    let seg2 = dir.path().join("seg2_trimmed.mp4");

    write_indexed(
        &seg1,
        "libx264",
        2,
        2,
        0,
        &[("preset", "ultrafast"), ("crf", "14")],
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    // Negative PTS for the first 80 packets writes an MP4 edit list (`elst`) marking
    // them AV_PKT_FLAG_DISCARD so segment 2 starts with an 80-packet discard run.
    write_indexed(
        &seg2,
        "libx264",
        90,
        90,
        0,
        &[("preset", "ultrafast"), ("crf", "10")],
        &[],
        (1, 30),
        (30, 1),
        |i| (i as i64) - 80,
        10,
    );

    // Verify segment 2's leading discard run actually exceeds `2 * cap` so the test
    // exercises mid-stream byte-pressure lockstep rather than trivially fitting.
    let cap = 4 * 1024;
    let (mut probe_demux, _) = PacketDemuxer::open(&seg2).unwrap();
    let mut discard_bytes = 0usize;
    let mut discard_count = 0usize;
    while let Some((pkt, _)) = probe_demux.next_packet().unwrap() {
        if pkt.has_discard() {
            discard_bytes += pkt.memory_bytes();
            discard_count += 1;
        }
    }
    assert!(
        discard_count >= 50 && discard_bytes > cap * 2,
        "fixture must have a discard run exceeding 2x cap (count={discard_count}, bytes={discard_bytes})"
    );

    let inputs = [FileInput::from_segments(vec![seg1, seg2]).unwrap()];
    let mut baseline = crate::FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
    let mut expected = Vec::new();
    while let Some(f) = baseline.next_frame().unwrap() {
        expected.push(decode_index(&f, 0));
    }
    assert!(
        expected.len() >= 12,
        "expected seg1 + visible seg2 frames, got {}",
        expected.len()
    );

    // Tight 4 KiB cap (< total size of the 80 discard packets) must stay bounded
    // both when render drains after every analysis frame AND when lookahead leads.
    for lead_cap in [1usize, 4usize] {
        let mut ringed = crate::FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
        ringed.enable_packet_ring(cap).unwrap();
        let mut rendered = Vec::new();
        let mut pending = 0usize;
        let mut eof = false;
        while !eof || pending > 0 {
            if !eof && pending < lead_cap && (pending == 0 || !ringed.packet_ring_budget_full()) {
                match ringed.next_analysis_frame().unwrap() {
                    Some(_) => pending += 1,
                    None if pending > 0 && ringed.packet_ring_budget_full() => {}
                    None => eof = true,
                }
                continue;
            }
            if pending == 0 {
                break;
            }
            let f = ringed
                .next_frame()
                .unwrap()
                .expect("render cursor must match analysis count");
            rendered.push(decode_index(&f, 0));
            pending -= 1;
        }
        let peak_bytes = ringed.packet_ring_peak_bytes();
        ringed.disable_packet_ring();
        assert_eq!(
            rendered, expected,
            "mid-stream discard-run output must match dense baseline (lead_cap={lead_cap})"
        );
        assert!(
            peak_bytes <= cap + 2 * 1024,
            "peak retained bytes {peak_bytes} exceeded tight budget {cap} + 1-packet margin (lead_cap={lead_cap}, discard_bytes={discard_bytes})"
        );
    }
}

#[test]
fn packet_ring_sparse_regressions_trimmed_intra_refresh_cadence_change_bframes_and_budget() {
    use crate::file_source::tests::{decode_index, write_indexed};
    use reco_core::source::FrameSource as _;
    use std::process::Command;

    let dir = tempfile::tempdir().unwrap();
    let regular = dir.path().join("regular.mp4");
    let regular_r = dir.path().join("regular_r.mp4");
    let bframes = dir.path().join("bframes.mp4");
    let intra = dir.path().join("intra.mp4");
    let cut15 = dir.path().join("cut15.mp4");
    let cut70 = dir.path().join("cut70.mp4");

    write_indexed(
        &regular,
        "libx264",
        90,
        15,
        0,
        &[
            ("preset", "ultrafast"),
            ("crf", "14"),
            (
                "x264-params",
                "keyint=15:min-keyint=15:scenecut=0:bframes=0:ref=1",
            ),
        ],
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );
    write_indexed(
        &regular_r,
        "libx264",
        90,
        15,
        0,
        &[
            ("preset", "ultrafast"),
            ("crf", "14"),
            (
                "x264-params",
                "keyint=15:min-keyint=15:scenecut=0:bframes=0:ref=1",
            ),
        ],
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        100,
    );
    write_indexed(
        &bframes,
        "libx264",
        45,
        15,
        2,
        &[("preset", "ultrafast"), ("crf", "14")],
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        200,
    );
    write_indexed(
        &intra,
        "libx264",
        90,
        15,
        0,
        &[
            ("preset", "ultrafast"),
            ("crf", "14"),
            (
                "x264-params",
                "intra-refresh=1:keyint=15:min-keyint=15:scenecut=0:bframes=0:ref=1",
            ),
        ],
        &[],
        (1, 30),
        (30, 1),
        |i| i as i64,
        0,
    );

    // 1. Stream-copy trim starting at recovery point (0.5s): 15 packets -> 1 decoded picture,
    //    70 packets -> 56 decoded pictures. Sparse must never invent frames or leave stale SegmentEnd.
    let ffmpeg_ok = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-ss",
            "0.5",
            "-i",
            intra.to_str().unwrap(),
            "-frames:v",
            "15",
            "-map",
            "0:v",
            "-c",
            "copy",
            cut15.to_str().unwrap(),
        ])
        .status()
        .is_ok_and(|s| s.success())
        && Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-ss",
                "0.5",
                "-i",
                intra.to_str().unwrap(),
                "-frames:v",
                "70",
                "-map",
                "0:v",
                "-c",
                "copy",
                cut70.to_str().unwrap(),
            ])
            .status()
            .is_ok_and(|s| s.success());
    if ffmpeg_ok {
        for (segs, stride) in [
            (vec![cut15.clone()], 15usize),
            (vec![cut15.clone(), regular.clone()], 15usize),
            (vec![cut70.clone(), regular.clone()], 60usize),
        ] {
            let inputs = [FileInput::from_segments(segs).unwrap()];
            let mut base = crate::FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
            let mut expected = Vec::new();
            while let Some(f) = base.next_frame().unwrap() {
                expected.push(decode_index(&f, 0));
            }
            let mut ringed = crate::FileSource::open_host(&inputs, FrameSync::ZERO, true).unwrap();
            ringed.set_analysis_stride(stride);
            ringed.enable_packet_ring(16 * 1024 * 1024).unwrap();
            let mut a_count = 0usize;
            let mut a_due = Vec::new();
            let mut rendered = Vec::new();
            let mut a_eof = false;
            let mut pending = 0usize;
            while !a_eof || pending > 0 {
                if !a_eof && pending < 20 {
                    match ringed.next_analysis_frame().unwrap() {
                        Some(AnalysisFrame::Frame(f)) => {
                            a_due.push((a_count, decode_index(&f, 0)));
                            a_count += 1;
                            pending += 1;
                        }
                        Some(AnalysisFrame::Skipped { .. }) => {
                            a_count += 1;
                            pending += 1;
                        }
                        None => a_eof = true,
                    }
                } else {
                    let f = ringed.next_frame().unwrap().expect("render frame");
                    rendered.push(decode_index(&f, 0));
                    pending -= 1;
                }
            }
            ringed.disable_packet_ring();
            assert_eq!(
                a_count,
                expected.len(),
                "trimmed intra-refresh analysis count (stride={stride})"
            );
            assert_eq!(
                rendered, expected,
                "trimmed intra-refresh render parity (stride={stride})"
            );
            for (idx, val) in a_due {
                assert_eq!(
                    val, expected[idx],
                    "trimmed intra-refresh due frame {idx} (stride={stride})"
                );
            }
        }
    }

    // 2. Stride change (31 -> 1) with -10,000 ppm negative drift repeating camera 1 raw frame 49:
    //    must materialize frame 49 instead of returning stale frame 31 pixels.
    let stereo = [
        FileInput::single(regular.clone()),
        FileInput::single(regular_r.clone()),
    ];
    let drift_sync = FrameSync::new(0, -10_000.0).unwrap();
    let mut base = crate::FileSource::open_host(&stereo, drift_sync, true).unwrap();
    let mut expected = Vec::new();
    while let Some(f) = base.next_frame().unwrap() {
        expected.push((decode_index(&f, 0), decode_index(&f, 1)));
    }
    let drift_cap = 32 * 1024;
    let mut ringed = crate::FileSource::open_host(&stereo, drift_sync, true).unwrap();
    ringed.set_analysis_stride(31);
    ringed.enable_packet_ring(drift_cap).unwrap();
    let mut pending = 0usize;
    for &exp_pair in expected.iter().take(50) {
        if pending >= 10 {
            let _ = ringed.next_frame().unwrap().unwrap();
            pending -= 1;
        }
        let af = ringed.next_analysis_frame().unwrap().unwrap();
        if let AnalysisFrame::Frame(f) = af {
            assert_eq!((decode_index(&f, 0), decode_index(&f, 1)), exp_pair);
        }
        pending += 1;
    }
    ringed.set_analysis_stride(1);
    let f50 = match ringed.next_analysis_frame().unwrap().unwrap() {
        AnalysisFrame::Frame(f) => (decode_index(&f, 0), decode_index(&f, 1)),
        AnalysisFrame::Skipped { .. } => panic!("stride=1 must deliver pixels at aligned=50"),
    };
    assert_eq!(
        f50, expected[50],
        "cadence change repeating skipped drift frame must materialize exact pixels"
    );
    assert!(
        ringed.packet_ring_peak_bytes() <= drift_cap,
        "cadence-change recovery must preserve matching threading and stay within packet budget (peak={}, cap={drift_cap})",
        ringed.packet_ring_peak_bytes()
    );
    ringed.disable_packet_ring();

    // 3. B-frame segment 0 followed by closed-GOP segment 1 must re-enable sparse skipping on segment 1.
    let mixed = [FileInput::from_segments(vec![bframes, regular.clone()]).unwrap()];
    let mut mixed_ring = crate::FileSource::open_host(&mixed, FrameSync::ZERO, true).unwrap();
    mixed_ring.set_analysis_stride(15);
    mixed_ring.enable_packet_ring(16 * 1024 * 1024).unwrap();
    let mut pending = 0usize;
    let mut a_eof = false;
    while !a_eof || pending > 0 {
        if !a_eof && pending < 15 {
            match mixed_ring.next_analysis_frame().unwrap() {
                Some(_) => pending += 1,
                None => a_eof = true,
            }
        } else {
            let _ = mixed_ring.next_frame().unwrap().unwrap();
            pending -= 1;
        }
    }
    let mixed_decoded = mixed_ring.upstream_stats().unwrap().frames_decoded;
    mixed_ring.disable_packet_ring();
    // Render = 135; dense analysis = 135 (270 total). Seg 1 sparse saves ~84 analysis decodes -> <= 200 total.
    assert!(
        mixed_decoded <= 200,
        "segment 1 after B-frame segment 0 should re-enable sparse skipping (decoded={mixed_decoded})"
    );

    // 4. Landing probe on intra-refresh under tight byte cap must stay bounded when render catches up.
    let tight_cap = 2 * 1024;
    let mut bounded =
        crate::FileSource::open_host(&[FileInput::single(intra)], FrameSync::ZERO, true).unwrap();
    bounded.set_analysis_stride(15);
    bounded.enable_packet_ring(tight_cap).unwrap();
    let mut pending = 0usize;
    let mut a_eof = false;
    let mut out_count = 0usize;
    while !a_eof || pending > 0 {
        if !a_eof && pending < 10 && (pending == 0 || !bounded.packet_ring_budget_full()) {
            match bounded.next_analysis_frame().unwrap() {
                Some(_) => pending += 1,
                None if pending > 0 && bounded.packet_ring_budget_full() => {}
                None => a_eof = true,
            }
            continue;
        }
        if pending == 0 {
            break;
        }
        let _ = bounded.next_frame().unwrap().expect("render frame");
        out_count += 1;
        pending -= 1;
    }
    let peak = bounded.packet_ring_peak_bytes();
    bounded.disable_packet_ring();
    assert_eq!(
        out_count, 90,
        "tight-cap intra-refresh must emit all 90 frames"
    );
    assert!(
        peak <= tight_cap * 3,
        "landing probe must not accumulate an entire GOP past byte cap (peak={peak}, cap={tight_cap})"
    );

    // 5. Dynamic stride `1 -> 30 -> 1` on software frame-threaded decode must stay in sync.
    let reg_input = [FileInput::single(regular)];
    let mut base = crate::FileSource::open_host(&reg_input, FrameSync::ZERO, true).unwrap();
    let mut regular_ref = Vec::new();
    while let Some(f) = base.next_frame().unwrap() {
        regular_ref.push(decode_index(&f, 0));
    }
    let mut dyn_ring = crate::FileSource::open_host(&reg_input, FrameSync::ZERO, true).unwrap();
    dyn_ring.set_analysis_stride(1);
    dyn_ring.enable_packet_ring(16 * 1024 * 1024).unwrap();
    let mut dyn_count = 0usize;
    for (aligned, &expected_idx) in regular_ref.iter().enumerate() {
        if aligned == 1 {
            dyn_ring.set_analysis_stride(30);
        } else if aligned == 3 {
            dyn_ring.set_analysis_stride(1);
        }
        match dyn_ring.next_analysis_frame().unwrap().unwrap() {
            AnalysisFrame::Frame(f) => {
                assert_eq!(
                    decode_index(&f, 0),
                    expected_idx,
                    "stride 1->30->1 analysis mismatch at frame {aligned}"
                );
            }
            AnalysisFrame::Skipped { .. } => {
                assert!(
                    aligned == 1 || aligned == 2,
                    "unexpected skipped frame at {aligned}"
                );
            }
        }
        let render = dyn_ring.next_frame().unwrap().unwrap();
        assert_eq!(
            decode_index(&render, 0),
            expected_idx,
            "stride 1->30->1 render mismatch at frame {aligned}"
        );
        dyn_count += 1;
    }
    assert_eq!(dyn_count, regular_ref.len());
    dyn_ring.disable_packet_ring();
}
