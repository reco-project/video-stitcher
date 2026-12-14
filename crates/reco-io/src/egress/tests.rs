//! Deterministic, non-ignored unit tests for [`PacketTee`], [`LiveEgress`],
//! [`StreamMonitor`], keyframe-aligned overflow recovery, reconnect, and FLV audio.

use std::collections::VecDeque;
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ffmpeg_next::{self as ffmpeg, Packet, Rational, Rescale, codec, format};

use super::rtmp::{NetworkSink, SilentAudio, validate_rtmp_tee};
use super::{
    EgressError, EgressOptions, FinishDeadline, LiveEgress, LocalMuxer, OwnedPacket,
    OwnedParameters, PacketSink, PacketTee, StreamStatus,
};
use crate::ffmpeg::encoder::container::{ContainerPolicy, OutputColor};
use crate::ffmpeg::encoder::{EncodeError, EncoderConfig, VideoEncoder};
use crate::output::Container;

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedPacket {
    is_audio: bool,
    is_key: bool,
    pts_us: i64,
}

#[derive(Default)]
struct MockControl {
    pause_writes: Mutex<bool>,
    pause_cvar: Condvar,
    paused_hit: AtomicBool,
    connect_outcomes: Mutex<VecDeque<Result<(), EgressError>>>,
    write_failures: Mutex<VecDeque<EgressError>>,
    received: Mutex<Vec<RecordedPacket>>,
    connect_count: AtomicUsize,
    flush_count: AtomicUsize,
    finished_end_us: Mutex<Option<i64>>,
}

impl MockControl {
    fn pause(&self) {
        *self.pause_writes.lock().unwrap() = true;
    }

    fn resume(&self) {
        *self.pause_writes.lock().unwrap() = false;
        self.pause_cvar.notify_all();
    }

    fn wait_until_paused(&self) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !self.paused_hit.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "mock sink never reached pause gate"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn received_snapshot(&self) -> Vec<RecordedPacket> {
        self.received.lock().unwrap().clone()
    }
}

struct MockSink {
    ctrl: Arc<MockControl>,
}

impl MockSink {
    fn new() -> (Self, Arc<MockControl>) {
        let ctrl = Arc::new(MockControl::default());
        (Self { ctrl: ctrl.clone() }, ctrl)
    }

    fn maybe_pause(&self) {
        let mut paused = self.ctrl.pause_writes.lock().unwrap();
        while *paused {
            self.ctrl.paused_hit.store(true, Ordering::Release);
            paused = self.ctrl.pause_cvar.wait(paused).unwrap();
        }
    }
}

impl PacketSink for MockSink {
    fn connect(&mut self) -> Result<(), EgressError> {
        self.ctrl.connect_count.fetch_add(1, Ordering::AcqRel);
        if let Some(outcome) = self.ctrl.connect_outcomes.lock().unwrap().pop_front() {
            return outcome;
        }
        Ok(())
    }

    fn write_video(
        &mut self,
        packet: &mut Packet,
        _src_tb: Rational,
        pts_us: i64,
        _duration_us: i64,
    ) -> Result<(), EgressError> {
        self.maybe_pause();
        if let Some(err) = self.ctrl.write_failures.lock().unwrap().pop_front() {
            return Err(err);
        }
        self.ctrl.received.lock().unwrap().push(RecordedPacket {
            is_audio: false,
            is_key: packet.is_key(),
            pts_us,
        });
        Ok(())
    }

    fn write_audio(&mut self, packet: &mut Packet, _src_tb: Rational) -> Result<(), EgressError> {
        self.maybe_pause();
        if let Some(err) = self.ctrl.write_failures.lock().unwrap().pop_front() {
            return Err(err);
        }
        self.ctrl.received.lock().unwrap().push(RecordedPacket {
            is_audio: true,
            is_key: false,
            pts_us: packet.pts().unwrap_or(0),
        });
        Ok(())
    }

    fn flush(&mut self) -> Result<(), EgressError> {
        self.ctrl.flush_count.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn finish(&mut self, video_end_us: i64) -> Result<(), EgressError> {
        *self.ctrl.finished_end_us.lock().unwrap() = Some(video_end_us);
        Ok(())
    }
}

fn synthetic_packet(pts_us: i64, key: bool) -> OwnedPacket {
    let mut pkt = Packet::copy(&[0xaa; 64]);
    pkt.set_pts(Some(pts_us));
    pkt.set_dts(Some(pts_us));
    pkt.set_duration(33_333);
    if key {
        pkt.set_flags(ffmpeg::packet::Flags::KEY);
    }
    OwnedPacket(pkt)
}

fn wait_for_status(
    monitor: &super::StreamMonitor,
    pred: impl Fn(&StreamStatus) -> bool,
) -> StreamStatus {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let status = monitor.status();
        if pred(&status) {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for status; last={status:?}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn encode_h264_packets(count: usize, gop: u32) -> (OwnedParameters, Vec<OwnedPacket>) {
    crate::init();
    let h264 = ffmpeg::encoder::find_by_name("libx264").expect("libx264");
    let mut enc = codec::context::Context::new_with_codec(h264)
        .encoder()
        .video()
        .unwrap();
    enc.set_width(64);
    enc.set_height(64);
    enc.set_format(ffmpeg::format::Pixel::YUV420P);
    enc.set_time_base((1, 1_000_000));
    enc.set_frame_rate(Some((30, 1)));
    enc.set_gop(gop);
    enc.set_max_b_frames(0);
    enc.set_flags(codec::Flags::GLOBAL_HEADER);
    let mut opts = ffmpeg::Dictionary::new();
    opts.set("preset", "ultrafast");
    opts.set("bf", "0");
    let mut enc = enc.open_with(opts).unwrap();
    let params = OwnedParameters::copy_from(&codec::Parameters::from(&enc));

    let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 64, 64);
    frame.data_mut(1).fill(128);
    frame.data_mut(2).fill(128);
    let mut packets = Vec::new();
    for i in 0..count {
        frame.data_mut(0).fill(32 + (i % 180) as u8);
        frame.set_pts(Some(i as i64 * 33_333));
        enc.send_frame(&frame).unwrap();
        let mut pkt = Packet::empty();
        while enc.receive_packet(&mut pkt).is_ok() {
            packets.push(OwnedPacket(pkt.clone()));
        }
    }
    enc.send_eof().unwrap();
    let mut pkt = Packet::empty();
    while enc.receive_packet(&mut pkt).is_ok() {
        packets.push(OwnedPacket(pkt.clone()));
    }
    (params, packets)
}

#[test]
fn local_master_never_blocks_or_fails_when_remote_is_stalled_or_broken() {
    let dir = tempfile::tempdir().unwrap();
    let (params, encoded) = encode_h264_packets(60, 15);
    assert_eq!(encoded.len(), 60);

    // Case 1: Slow / completely stalled remote consumer.
    let stalled_path = dir.path().join("stalled_local.mp4");
    let local = LocalMuxer::open(
        &stalled_path,
        Container::Mp4,
        params.as_params(),
        Rational(30, 1),
        false,
        None,
        Default::default(),
        None,
    )
    .unwrap();
    let (sink, ctrl) = MockSink::new();
    ctrl.pause();
    let live = LiveEgress::spawn(
        sink,
        EgressOptions {
            queue_capacity: 4,
            ..Default::default()
        },
    );
    let monitor = live.monitor();
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

    let mut tee = PacketTee::new(local, live);
    let start = Instant::now();
    for pkt in &encoded {
        let mut copy = pkt.0.clone();
        let pts = copy.pts().unwrap_or(0);
        tee.write_video(&mut copy, Rational(1, 1_000_000), pts, 33_333)
            .unwrap();
    }
    // Writing all 60 packets synchronously to local master while remote is completely blocked must be instant.
    assert!(start.elapsed() < Duration::from_secs(1));
    assert!(monitor.dropped_packets() > 0);
    assert!(matches!(monitor.status(), StreamStatus::Degraded { .. }));

    // Unblock remote so finish drains cleanly.
    ctrl.resume();
    tee.finish(60 * 33_333).unwrap();
    assert_eq!(monitor.status(), StreamStatus::Finished);

    // Local master MP4 must have all 60 frames intact.
    let mut dec = crate::ffmpeg::decoder::VideoDecoder::open_software(&stalled_path).unwrap();
    let mut count = 0;
    while dec.next_frame().unwrap().is_some() {
        count += 1;
    }
    assert_eq!(count, 60);

    // Case 2: Permanently failing remote consumer (zero reconnects).
    let broken_path = dir.path().join("broken_local.mp4");
    let local = LocalMuxer::open(
        &broken_path,
        Container::Mp4,
        params.as_params(),
        Rational(30, 1),
        false,
        None,
        Default::default(),
        None,
    )
    .unwrap();
    let (sink, ctrl) = MockSink::new();
    ctrl.connect_outcomes
        .lock()
        .unwrap()
        .push_back(Err(EgressError::Transport("connection refused".into())));
    let live = LiveEgress::spawn(
        sink,
        EgressOptions {
            queue_capacity: 4,
            max_reconnect_attempts: 0,
            ..Default::default()
        },
    );
    let monitor = live.monitor();
    let mut tee = PacketTee::new(local, live);
    for pkt in &encoded {
        let mut copy = pkt.0.clone();
        let pts = copy.pts().unwrap_or(0);
        tee.write_video(&mut copy, Rational(1, 1_000_000), pts, 33_333)
            .unwrap();
    }
    tee.finish(60 * 33_333).unwrap();
    assert!(matches!(monitor.status(), StreamStatus::Failed(_)));

    let mut dec = crate::ffmpeg::decoder::VideoDecoder::open_software(&broken_path).unwrap();
    let mut count = 0;
    while dec.next_frame().unwrap().is_some() {
        count += 1;
    }
    assert_eq!(count, 60);
}

#[test]
fn overflow_drops_non_keyframes_and_recovers_cleanly_on_next_keyframe() {
    let (sink, ctrl) = MockSink::new();
    let mut live = LiveEgress::spawn(
        sink,
        EgressOptions {
            queue_capacity: 3,
            ..Default::default()
        },
    );
    let monitor = live.monitor();
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

    // Pause sink and trigger pause gate with packet 0 (keyframe).
    ctrl.pause();
    assert!(live.try_push_video(
        synthetic_packet(0, true),
        Rational(1, 1_000_000),
        true,
        0,
        33_333
    ));
    ctrl.wait_until_paused();

    // Fill all 3 queue slots (frames 1, 2, 3), then overflow with 4, 5, audio, and 6.
    for i in 1..=3 {
        assert!(live.try_push_video(
            synthetic_packet(i * 100, false),
            Rational(1, 1_000_000),
            false,
            i * 100,
            33_333
        ));
    }
    assert!(!live.try_push_video(
        synthetic_packet(400, false),
        Rational(1, 1_000_000),
        false,
        400,
        33_333
    ));
    assert!(!live.try_push_audio(synthetic_packet(450, false), Rational(1, 1_000_000)));
    assert!(!live.try_push_video(
        synthetic_packet(500, false),
        Rational(1, 1_000_000),
        false,
        500,
        33_333
    ));
    assert!(matches!(
        monitor.status(),
        StreamStatus::Degraded { dropped_packets: 3 }
    ));

    // Unblock sink so queue drains completely (frames 0..=3 received).
    ctrl.resume();
    let deadline = Instant::now() + Duration::from_secs(2);
    while ctrl.received_snapshot().len() < 4 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }

    // Even with an empty queue, non-keyframe frame 6 and audio MUST still be dropped until a keyframe arrives.
    assert!(!live.try_push_video(
        synthetic_packet(600, false),
        Rational(1, 1_000_000),
        false,
        600,
        33_333
    ));
    assert!(!live.try_push_audio(synthetic_packet(650, false), Rational(1, 1_000_000)));

    // Keyframe 7 clears recovery state and resumes normal delivery (7, 8).
    assert!(live.try_push_video(
        synthetic_packet(700, true),
        Rational(1, 1_000_000),
        true,
        700,
        33_333
    ));
    assert!(live.try_push_video(
        synthetic_packet(800, false),
        Rational(1, 1_000_000),
        false,
        800,
        33_333
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    live.request_flush();
    assert_eq!(live.finish(900), StreamStatus::Finished);
    assert!(ctrl.flush_count.load(Ordering::Acquire) >= 1);
    assert_eq!(*ctrl.finished_end_us.lock().unwrap(), Some(900));
    assert_eq!(monitor.dropped_packets(), 5);

    let received = ctrl.received_snapshot();
    let pts: Vec<_> = received.iter().map(|p| (p.pts_us, p.is_key)).collect();
    assert_eq!(
        pts,
        vec![
            (0, true),
            (100, false),
            (200, false),
            (300, false),
            (700, true),
            (800, false),
        ]
    );
}

#[test]
fn monitor_transitions_across_reconnect_and_cancellation() {
    // 1. Mid-stream write error triggers Reconnecting -> keyframe alignment -> Live -> Finished.
    let (sink, ctrl) = MockSink::new();
    ctrl.write_failures
        .lock()
        .unwrap()
        .push_back(EgressError::Transport("broken pipe".into()));
    let mut live = LiveEgress::spawn(
        sink,
        EgressOptions {
            queue_capacity: 8,
            max_reconnect_attempts: 2,
            reconnect_backoff: Duration::from_millis(10),
            ..Default::default()
        },
    );
    let monitor = live.monitor();
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

    // Packet 0 triggers write error -> worker reconnects; packet 1 (non-key) must be skipped, packet 2 (key) delivered.
    live.try_push_video(
        synthetic_packet(0, true),
        Rational(1, 1_000_000),
        true,
        0,
        33_333,
    );
    live.try_push_video(
        synthetic_packet(100, false),
        Rational(1, 1_000_000),
        false,
        100,
        33_333,
    );
    live.try_push_video(
        synthetic_packet(200, true),
        Rational(1, 1_000_000),
        true,
        200,
        33_333,
    );
    live.try_push_video(
        synthetic_packet(300, false),
        Rational(1, 1_000_000),
        false,
        300,
        33_333,
    );

    let deadline = Instant::now() + Duration::from_secs(2);
    while ctrl.received_snapshot().len() < 2 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for post-reconnect packets; status={:?}",
            monitor.status()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    assert_eq!(live.finish(400), StreamStatus::Finished);
    assert_eq!(ctrl.connect_count.load(Ordering::Acquire), 2);
    assert_eq!(monitor.dropped_packets(), 1);
    let received: Vec<_> = ctrl
        .received_snapshot()
        .into_iter()
        .map(|p| (p.pts_us, p.is_key))
        .collect();
    assert_eq!(received, vec![(200, true), (300, false)]);

    // 2. Caller cancellation interrupts reconnect backoff immediately and reports Cancelled.
    let (sink, ctrl) = MockSink::new();
    ctrl.connect_outcomes
        .lock()
        .unwrap()
        .push_back(Err(EgressError::Transport("offline".into())));
    let flag = Arc::new(AtomicBool::new(false));
    let mut live = LiveEgress::spawn(
        sink,
        EgressOptions {
            max_reconnect_attempts: 5,
            reconnect_backoff: Duration::from_secs(5),
            interrupted: Some(flag.clone()),
            ..Default::default()
        },
    );
    let monitor = live.monitor();
    wait_for_status(&monitor, |s| {
        matches!(s, StreamStatus::Reconnecting { attempt: 1, .. })
    });
    let start = Instant::now();
    flag.store(true, Ordering::Relaxed);
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Cancelled));
    assert_eq!(live.finish(0), StreamStatus::Cancelled);
    assert!(start.elapsed() < Duration::from_secs(1));
}

#[test]
fn rtmp_validation_silent_audio_and_stalled_peer_isolation() {
    crate::init();
    let dir = tempfile::tempdir().unwrap();

    // SilentAudio initializes planar samples to zero and generates FLV AAC matching video timeline.
    {
        let flv_path = dir.path().join("silent.flv");
        let mut octx = format::output_as(&flv_path, "flv").unwrap();
        let silent = SilentAudio::new(&mut octx).unwrap();
        assert_eq!(silent.frame.planes(), 2);
        for plane in 0..silent.frame.planes() {
            assert!(silent.frame.data(plane).iter().all(|&b| b == 0));
        }
    }

    // Tee real H.264 packets into a local FLV NetworkSink (no source audio -> SilentAudio synthesized).
    let (params, encoded) = encode_h264_packets(30, 15);
    let master_mp4 = dir.path().join("master.mp4");
    let tee_flv = dir.path().join("tee.flv");
    let local = LocalMuxer::open(
        &master_mp4,
        Container::Mp4,
        params.as_params(),
        Rational(30, 1),
        false,
        None,
        Default::default(),
        None,
    )
    .unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let finish_deadline = FinishDeadline::new();
    let flv_sink = NetworkSink::new(
        tee_flv.to_string_lossy().into_owned(),
        ContainerPolicy::for_container(Container::Flv),
        OutputColor::default(),
        Rational(30, 1),
        false,
        OwnedParameters::copy_from(params.as_params()),
        None,
        true,
        Duration::from_secs(5),
        None,
        stop.clone(),
        finish_deadline.clone(),
    );
    let live = LiveEgress::spawn_with_control(
        flv_sink,
        EgressOptions::default(),
        false,
        stop,
        finish_deadline,
    );
    let monitor = live.monitor();
    let mut tee = PacketTee::new(local, live);
    for pkt in &encoded {
        let mut copy = pkt.0.clone();
        let pts = copy.pts().unwrap_or(0);
        tee.write_video(&mut copy, Rational(1, 1_000_000), pts, 33_333)
            .unwrap();
    }
    tee.finish(30 * 33_333).unwrap();
    assert_eq!(monitor.status(), StreamStatus::Finished);

    // Inspect FLV: contains both 30 video packets and synthesized AAC audio packets covering ~1s.
    let mut ictx = format::input(&tee_flv).unwrap();
    let (mut v_count, mut a_count, mut a_end_us) = (0usize, 0usize, 0i64);
    for (stream, pkt) in ictx.packets() {
        match stream.parameters().medium() {
            ffmpeg::media::Type::Video => v_count += 1,
            ffmpeg::media::Type::Audio => {
                a_count += 1;
                if let Some(pts) = pkt.pts() {
                    let end = (pts + pkt.duration()).rescale(stream.time_base(), (1, 1_000_000));
                    a_end_us = a_end_us.max(end);
                }
            }
            _ => {}
        }
    }
    assert_eq!(v_count, 30);
    assert!(a_count > 30, "expected silent AAC packets, got {a_count}");
    assert!(a_end_us >= 950_000, "silent audio too short: {a_end_us}");

    // Validation rejects bad URL without leaking secret key, non-H.264, B-frame video, and non-AAC/MP3 audio.
    let err = validate_rtmp_tee("rtsp://host/secret-key", params.as_params(), None).unwrap_err();
    assert!(err.contains("RTMP") && !err.contains("secret-key"));
    assert!(validate_rtmp_tee("rtmp://127.0.0.1/live/k", params.as_params(), None).is_ok());

    let mut bframe_params = params.as_params().clone();
    // SAFETY: `bframe_params` owns writable AVCodecParameters for test validation.
    unsafe {
        (*bframe_params.as_mut_ptr()).video_delay = 2;
    }
    assert!(validate_rtmp_tee("rtmp://127.0.0.1/live/k", &bframe_params, None).is_err());

    let mut hevc_params = params.as_params().clone();
    // SAFETY: `hevc_params` owns writable AVCodecParameters for test validation.
    unsafe {
        (*hevc_params.as_mut_ptr()).codec_id = ffmpeg::sys::AVCodecID::AV_CODEC_ID_HEVC;
    }
    assert!(validate_rtmp_tee("rtmp://127.0.0.1/live/k", &hevc_params, None).is_err());

    let mut pcm_audio = codec::Parameters::new();
    // SAFETY: `pcm_audio` owns writable AVCodecParameters for test validation.
    unsafe {
        (*pcm_audio.as_mut_ptr()).codec_type = ffmpeg::sys::AVMediaType::AVMEDIA_TYPE_AUDIO;
        (*pcm_audio.as_mut_ptr()).codec_id = ffmpeg::sys::AVCodecID::AV_CODEC_ID_PCM_S16LE;
    }
    assert!(
        validate_rtmp_tee(
            "rtmp://127.0.0.1/live/k",
            params.as_params(),
            Some(&pcm_audio)
        )
        .is_err()
    );

    // Tee with copied source AAC audio preserves exact AAC payload parity instead of synthesizing silence.
    let aac_codec = ffmpeg::encoder::find(codec::Id::AAC).expect("AAC encoder");
    let mut aac_enc = codec::context::Context::new_with_codec(aac_codec)
        .encoder()
        .audio()
        .unwrap();
    aac_enc.set_rate(44_100);
    aac_enc.set_format(ffmpeg::format::Sample::F32(
        ffmpeg::format::sample::Type::Planar,
    ));
    aac_enc.set_channel_layout(ffmpeg::ChannelLayout::STEREO);
    aac_enc.set_bit_rate(128_000);
    aac_enc.set_time_base(Rational(1, 44_100));
    aac_enc.set_flags(codec::Flags::GLOBAL_HEADER);
    let mut aac_enc = aac_enc.open().unwrap();
    let aac_params = codec::Parameters::from(&aac_enc);
    assert!(
        validate_rtmp_tee(
            "rtmp://127.0.0.1/live/k",
            params.as_params(),
            Some(&aac_params)
        )
        .is_ok()
    );

    let mut aframe = ffmpeg::frame::Audio::new(
        ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Planar),
        1024,
        ffmpeg::ChannelLayout::STEREO,
    );
    aframe.set_rate(44_100);
    // Write a non-zero 440 Hz tone so copied packets differ from silence.
    for plane in 0..aframe.planes() {
        let bytes = aframe.data_mut(plane);
        for (i, chunk) in bytes.chunks_exact_mut(4).enumerate() {
            let sample = ((i as f32 * 440.0 * std::f32::consts::TAU) / 44_100.0).sin() * 0.25;
            chunk.copy_from_slice(&sample.to_ne_bytes());
        }
    }
    let mut aac_packets = Vec::new();
    for i in 0..10i64 {
        aframe.set_pts(Some(i * 1024));
        aac_enc.send_frame(&aframe).unwrap();
        let mut pkt = Packet::empty();
        while aac_enc.receive_packet(&mut pkt).is_ok() {
            aac_packets.push(pkt.clone());
        }
    }
    aac_enc.send_eof().unwrap();
    let mut pkt = Packet::empty();
    while aac_enc.receive_packet(&mut pkt).is_ok() {
        aac_packets.push(pkt.clone());
    }
    assert!(!aac_packets.is_empty());

    let copy_mp4 = dir.path().join("copy_master.mp4");
    let copy_flv = dir.path().join("copy_tee.flv");
    let local_copy = LocalMuxer::open(
        &copy_mp4,
        Container::Mp4,
        params.as_params(),
        Rational(30, 1),
        false,
        Some((&aac_params, Rational(1, 44_100))),
        Default::default(),
        None,
    )
    .unwrap();
    let stop_copy = Arc::new(AtomicBool::new(false));
    let finish_copy = FinishDeadline::new();
    let flv_copy = NetworkSink::new(
        copy_flv.to_string_lossy().into_owned(),
        ContainerPolicy::for_container(Container::Flv),
        OutputColor::default(),
        Rational(30, 1),
        false,
        OwnedParameters::copy_from(params.as_params()),
        Some((OwnedParameters::copy_from(&aac_params), Rational(1, 44_100))),
        false,
        Duration::from_secs(5),
        None,
        stop_copy.clone(),
        finish_copy.clone(),
    );
    let live_copy = LiveEgress::spawn_with_control(
        flv_copy,
        EgressOptions::default(),
        false,
        stop_copy,
        finish_copy,
    );
    let mon_copy = live_copy.monitor();
    let mut tee_copy = PacketTee::new(local_copy, live_copy);
    for pkt in encoded.iter().take(10) {
        let mut copy = pkt.0.clone();
        let pts = copy.pts().unwrap_or(0);
        tee_copy
            .write_video(&mut copy, Rational(1, 1_000_000), pts, 33_333)
            .unwrap();
    }
    for pkt in &aac_packets {
        let mut copy = pkt.clone();
        tee_copy
            .write_audio(&mut copy, Rational(1, 44_100))
            .unwrap();
    }
    tee_copy.finish(10 * 33_333).unwrap();
    assert_eq!(mon_copy.status(), StreamStatus::Finished);

    let read_audio_payloads = |path: &Path| -> Vec<Vec<u8>> {
        let mut ictx = format::input(path).unwrap();
        ictx.packets()
            .filter(|(s, _)| s.parameters().medium() == ffmpeg::media::Type::Audio)
            .map(|(_, p)| p.data().unwrap_or(&[]).to_vec())
            .collect()
    };
    let master_audio = read_audio_payloads(&copy_mp4);
    let tee_audio = read_audio_payloads(&copy_flv);
    assert_eq!(master_audio.len(), aac_packets.len());
    assert_eq!(tee_audio, master_audio);

    // End-to-end VideoEncoder with an invalid stream_url preserves local recording and reports Failed.
    let kept = dir.path().join("kept.mp4");
    let cfg = EncoderConfig {
        encoder_name: Some("libx264".into()),
        preset: Some("ultrafast".into()),
        low_latency: true,
        stream_url: Some("rtsp://invalid.example/private-key".into()),
        ..Default::default()
    };
    let mut enc = VideoEncoder::new(&kept, 64, 64, Rational(30, 1), &cfg).unwrap();
    let mon = enc.stream_monitor().unwrap();
    for _ in 0..3 {
        enc.write_nv12_frame(&[128; 64 * 64 * 3 / 2], None).unwrap();
    }
    enc.finish().unwrap();
    let StreamStatus::Failed(reason) = mon.status() else {
        panic!("expected Failed monitor, got {:?}", mon.status());
    };
    assert!(reason.contains("RTMP") && !reason.contains("private-key"));

    // Live-only mode against an unanswered TCP listener honors cancellation quickly.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("rtmp://{}/live/cancel", listener.local_addr().unwrap());
    let flag = Arc::new(AtomicBool::new(false));
    let cancel = flag.clone();
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(80));
        cancel.store(true, Ordering::Relaxed);
    });
    let live_cfg = EncoderConfig {
        encoder_name: Some("libx264".into()),
        preset: Some("ultrafast".into()),
        container: Container::Flv,
        interrupted: Some(flag),
        network_timeout: Some(Duration::from_secs(5)),
        ..Default::default()
    };
    let start = Instant::now();
    let err = VideoEncoder::new(Path::new(&url), 64, 64, Rational(30, 1), &live_cfg)
        .err()
        .expect("cancelled live-only open must fail");
    assert!(matches!(err, EncodeError::Cancelled), "got {err:?}");
    assert!(start.elapsed() < Duration::from_secs(2));
    canceller.join().unwrap();
}

#[test]
fn pacing_drain_timeout_panic_guard_and_timebase_rescale() {
    crate::ffmpeg::init();
    let dir = tempfile::tempdir().unwrap();
    let (params, encoded) = encode_h264_packets(8, 4);

    // 1. Media pacing slows active live egress to media timestamps, and stops once egress closes.
    {
        let local_path = dir.path().join("paced.mp4");
        let local = LocalMuxer::open(
            &local_path,
            Container::Mp4,
            params.as_params(),
            Rational(30, 1),
            false,
            None,
            Default::default(),
            None,
        )
        .unwrap();
        let ctrl = Arc::new(MockControl::default());
        let live = LiveEgress::spawn(
            MockSink { ctrl },
            EgressOptions {
                pace_media: true,
                ..Default::default()
            },
        );
        let mut tee = PacketTee::new(local, live);
        let t0 = Instant::now();
        for (i, pkt) in encoded.iter().take(4).enumerate() {
            let mut copy = pkt.0.clone();
            let pts_us = (i as i64) * 33_333;
            copy.set_pts(Some(pts_us));
            copy.set_dts(Some(pts_us));
            tee.write_video(&mut copy, Rational(1, 1_000_000), pts_us, 33_333)
                .unwrap();
        }
        assert!(
            t0.elapsed() >= Duration::from_millis(75),
            "4 frames at 30fps must pace at media speed, elapsed {:?}",
            t0.elapsed()
        );
        tee.finish(4 * 33_333).unwrap();
    }

    // 2. Bounded drain timeout stops finish() against a trickle sink instead of waiting for every queued packet.
    {
        struct TrickleSink;
        impl PacketSink for TrickleSink {
            fn connect(&mut self) -> Result<(), EgressError> {
                Ok(())
            }
            fn write_video(
                &mut self,
                _: &mut Packet,
                _: Rational,
                _: i64,
                _: i64,
            ) -> Result<(), EgressError> {
                std::thread::sleep(Duration::from_millis(40));
                Ok(())
            }
            fn write_audio(&mut self, _: &mut Packet, _: Rational) -> Result<(), EgressError> {
                Ok(())
            }
            fn finish(&mut self, _: i64) -> Result<(), EgressError> {
                Ok(())
            }
        }
        let mut live = LiveEgress::spawn(
            TrickleSink,
            EgressOptions {
                queue_capacity: 32,
                network_timeout: Duration::from_millis(90),
                max_reconnect_attempts: 0,
                ..Default::default()
            },
        );
        for (i, pkt) in encoded.iter().cycle().take(20).enumerate() {
            let pts_us = i as i64 * 33_333;
            live.try_push_video(
                OwnedPacket(pkt.0.clone()),
                Rational(1, 1_000_000),
                i % 4 == 0,
                pts_us,
                33_333,
            );
        }
        let t0 = Instant::now();
        let status = live.finish(20 * 33_333);
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "drain timeout must cap finish(), elapsed {:?}",
            t0.elapsed()
        );
        assert!(
            matches!(status, StreamStatus::Failed(ref msg) if msg.contains("drain timed out")),
            "expected drain timeout failure, got {status:?}"
        );
    }

    // 3. A panicking PacketSink closes the queue and transitions StreamStatus to Failed.
    {
        struct PanickingSink;
        impl PacketSink for PanickingSink {
            fn connect(&mut self) -> Result<(), EgressError> {
                panic!("simulated transport panic");
            }
            fn write_video(
                &mut self,
                _: &mut Packet,
                _: Rational,
                _: i64,
                _: i64,
            ) -> Result<(), EgressError> {
                Ok(())
            }
            fn write_audio(&mut self, _: &mut Packet, _: Rational) -> Result<(), EgressError> {
                Ok(())
            }
            fn finish(&mut self, _: i64) -> Result<(), EgressError> {
                Ok(())
            }
        }
        let mut live = LiveEgress::spawn(PanickingSink, EgressOptions::default());
        let status = live.finish(0);
        assert!(live.is_closed());
        assert!(
            matches!(status, StreamStatus::Failed(ref msg) if msg.contains("panicked")),
            "expected panic status, got {status:?}"
        );
    }

    // 4. Non-microsecond src_tb still rescales fallback duration_us from microseconds (1/1_000_000).
    {
        let out_90k = dir.path().join("tb90k.mp4");
        let mut muxer = LocalMuxer::open(
            &out_90k,
            Container::Mp4,
            params.as_params(),
            Rational(30, 1),
            false,
            None,
            Default::default(),
            None,
        )
        .unwrap();
        let src_tb = Rational(1, 90_000);
        for (i, pkt) in encoded.iter().take(4).enumerate() {
            let mut copy = pkt.0.clone();
            let pts_90k = (i as i64) * 3_000;
            copy.set_pts(Some(pts_90k));
            copy.set_dts(Some(pts_90k));
            copy.set_duration(0);
            muxer.write_video(&mut copy, src_tb, 33_333).unwrap();
        }
        muxer.finish().unwrap();
        let ictx = format::input(&out_90k).unwrap();
        let stream = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
        let dur_us = stream
            .duration()
            .rescale(stream.time_base(), Rational(1, 1_000_000));
        assert!(
            (120_000..=150_000).contains(&dur_us),
            "expected ~133ms total duration for 4x33.3ms frames under 90kHz src_tb, got {dur_us}us"
        );
    }

    // 5. Cancelling optional live tee during pacing never aborts or truncates local recording.
    {
        let cancel_path = dir.path().join("tee_cancel_local.mp4");
        let local = LocalMuxer::open(
            &cancel_path,
            Container::Mp4,
            params.as_params(),
            Rational(30, 1),
            false,
            None,
            Default::default(),
            None,
        )
        .unwrap();
        let interrupted = Arc::new(AtomicBool::new(false));
        let (sink, _ctrl) = MockSink::new();
        let live = LiveEgress::spawn(
            sink,
            EgressOptions {
                pace_media: true,
                interrupted: Some(interrupted.clone()),
                ..Default::default()
            },
        );
        let mut tee = PacketTee::new(local, live);
        for (i, pkt) in encoded.iter().take(6).enumerate() {
            if i == 2 {
                interrupted.store(true, Ordering::Relaxed);
            }
            let mut copy = pkt.0.clone();
            // Large future PTS after cancel ensures pacing would block/return Cancelled if propagated.
            let pts_us = if i < 2 {
                (i as i64) * 33_333
            } else {
                (i as i64) * 1_000_000
            };
            copy.set_pts(Some(pts_us));
            copy.set_dts(Some(pts_us));
            tee.write_video(&mut copy, Rational(1, 1_000_000), pts_us, 33_333)
                .unwrap();
        }
        tee.finish(6_000_000).unwrap();
        let mut ictx = format::input(&cancel_path).unwrap();
        let local_packets = ictx.packets().count();
        assert_eq!(local_packets, 6, "cancel must not drop local master tail");
    }

    // 6. LocalMuxer rejects paths with embedded NUL as InvalidConfig instead of panicking.
    {
        let err = LocalMuxer::open(
            Path::new("bad\0path.mp4"),
            Container::Mp4,
            params.as_params(),
            Rational(30, 1),
            false,
            None,
            Default::default(),
            None,
        )
        .err()
        .expect("embedded NUL path must error");
        assert!(matches!(err, EncodeError::InvalidConfig(_)), "got {err:?}");
    }

    // 7. Reconnect with a pre-gap keyframe still queued preserves the producer's overflow gate.
    {
        let (sink, ctrl) = MockSink::new();
        ctrl.pause();
        ctrl.write_failures
            .lock()
            .unwrap()
            .push_back(EgressError::Transport("stalled write failed".into()));
        let mut live = LiveEgress::spawn(
            sink,
            EgressOptions {
                queue_capacity: 2,
                max_reconnect_attempts: 2,
                reconnect_backoff: Duration::from_millis(5),
                ..Default::default()
            },
        );
        let tb = Rational(1, 1_000_000);
        // Packet 0 enters write_video and pauses before failing.
        assert!(live.try_push_video(OwnedPacket(encoded[0].0.clone()), tb, true, 0, 33_333));
        ctrl.wait_until_paused();

        // Fill queue with [K1(100), P2(200)], then overflow P3(300) so awaiting_keyframe = true.
        assert!(live.try_push_video(OwnedPacket(encoded[0].0.clone()), tb, true, 100, 33_333));
        assert!(live.try_push_video(OwnedPacket(encoded[1].0.clone()), tb, false, 200, 33_333));
        assert!(!live.try_push_video(OwnedPacket(encoded[2].0.clone()), tb, false, 300, 33_333));

        // Release failing write 0 -> triggers reconnect while [K1(100), P2(200)] remain queued.
        ctrl.resume();
        let deadline = Instant::now() + Duration::from_secs(2);
        while ctrl.received_snapshot().len() < 2 {
            assert!(Instant::now() < deadline, "timed out waiting for [K1, P2]");
            std::thread::sleep(Duration::from_millis(2));
        }

        // P4(400) arrives after missing P3(300): must still be dropped until K2(500).
        assert!(!live.try_push_video(OwnedPacket(encoded[3].0.clone()), tb, false, 400, 33_333));
        assert!(live.try_push_video(OwnedPacket(encoded[0].0.clone()), tb, true, 500, 33_333));
        assert_eq!(live.finish(600), StreamStatus::Finished);

        let pts: Vec<i64> = ctrl
            .received_snapshot()
            .into_iter()
            .map(|p| p.pts_us)
            .collect();
        assert_eq!(
            pts,
            vec![100, 200, 500],
            "P4 must be gated after missing P3 even though reconnect saw K1"
        );
    }
}

#[test]
fn rtmps_rejects_untrusted_certificate_before_sending_media() {
    use std::process::{Child, Command, Stdio};

    crate::ffmpeg::init();
    if !Command::new("openssl")
        .arg("version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
    {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let key = dir.path().join("key.pem");
    let cert = dir.path().join("cert.pem");
    let req = Command::new("openssl")
        .args([
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
        ])
        .arg(&key)
        .arg("-out")
        .arg(&cert)
        .output()
        .unwrap();
    assert!(
        req.status.success(),
        "{}",
        String::from_utf8_lossy(&req.stderr)
    );

    let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = reservation.local_addr().unwrap();
    drop(reservation);

    let app_bytes = dir.path().join("application-bytes.bin");
    let tls_log = dir.path().join("tls.log");

    struct KillOnDrop(Child);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let mut server = KillOnDrop(
        Command::new("openssl")
            .args([
                "s_server",
                "-accept",
                &address.to_string(),
                "-naccept",
                "1",
                "-quiet",
                "-state",
                "-ign_eof",
                "-cert",
            ])
            .arg(&cert)
            .arg("-key")
            .arg(&key)
            .stdin(Stdio::null())
            .stdout(std::fs::File::create(&app_bytes).unwrap())
            .stderr(std::fs::File::create(&tls_log).unwrap())
            .spawn()
            .unwrap(),
    );

    // Wait for `openssl s_server` to bind without consuming its single `-naccept 1` slot.
    let listen_deadline = Instant::now() + Duration::from_secs(3);
    #[cfg(target_os = "linux")]
    {
        let port_hex = format!(":{:04X}", address.port());
        loop {
            assert!(
                server.0.try_wait().unwrap().is_none(),
                "openssl s_server exited before listening: {}",
                std::fs::read_to_string(&tls_log).unwrap_or_default()
            );
            let listening = std::fs::read_to_string("/proc/net/tcp")
                .unwrap_or_default()
                .lines()
                .any(|line| {
                    let mut cols = line.split_whitespace();
                    let local = cols.nth(1).unwrap_or("");
                    let state = cols.nth(1).unwrap_or("");
                    local.ends_with(&port_hex) && state == "0A"
                });
            if listening {
                break;
            }
            assert!(
                Instant::now() < listen_deadline,
                "openssl s_server never started listening"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = listen_deadline;
        std::thread::sleep(Duration::from_millis(150));
    }

    let (params, _) = encode_h264_packets(4, 4);
    let url = format!("rtmps://{address}/live/tls-check");
    let stop = Arc::new(AtomicBool::new(false));
    let mut sink = NetworkSink::new(
        url,
        ContainerPolicy::for_container(Container::Flv),
        OutputColor::default(),
        Rational(30, 1),
        false,
        params,
        None,
        true,
        Duration::from_secs(3),
        None,
        stop,
        FinishDeadline::new(),
    );
    let err = sink
        .connect()
        .expect_err("rtmps:// with tls_verify=1 must reject self-signed certificate");
    assert!(matches!(err, EgressError::Transport(_)), "got {err:?}");

    let exit_deadline = Instant::now() + Duration::from_secs(3);
    while server.0.try_wait().unwrap().is_none() && Instant::now() < exit_deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    drop(server);

    assert_eq!(
        std::fs::metadata(&app_bytes).unwrap().len(),
        0,
        "RTMP application bytes crossed an unverified TLS connection"
    );
    let log = std::fs::read_to_string(&tls_log).unwrap();
    assert!(
        log.contains("SSL_accept:"),
        "TLS handshake was not exercised on server: {log}"
    );
}

#[test]
fn media_pacer_excludes_queue_mutex_contention_from_pacing_tracker() {
    use reco_core::sink::PacingTracker;

    use super::{MediaPacer, QueueState, SharedQueue, StreamMonitor};

    let stop = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(SharedQueue {
        state: Mutex::new(QueueState::new(4)),
        cvar: Condvar::new(),
        monitor: StreamMonitor::new(StreamStatus::Live),
        interrupted: None,
        stop: Arc::clone(&stop),
        finish_deadline: FinishDeadline::new(),
    });
    let tracker = PacingTracker::new();
    let mut pacer = MediaPacer::default();
    // Anchor origin at pts = 0.
    pacer.pace(0, &shared, Some(&tracker)).unwrap();

    let worker_shared = Arc::clone(&shared);
    let worker_tracker = tracker.clone();
    let t_start = Instant::now();
    let handle = std::thread::spawn(move || {
        // 200 ms target spans multiple 20 ms sleep chunks.
        pacer.pace(200_000, &worker_shared, Some(&worker_tracker))
    });

    // Wait until the first 20 ms sleep chunk begins.
    let deadline = Instant::now() + Duration::from_secs(2);
    while tracker.overlap(t_start, Instant::now()).is_zero() {
        assert!(Instant::now() < deadline, "pacer never entered first sleep");
        std::thread::sleep(Duration::from_millis(1));
    }

    // Hold `shared.state` across the chunk boundary so the pacer blocks on mutex acquisition
    // between chunk 1 and chunk 2. The sleep guard must drop BEFORE waiting on the mutex.
    let lock_guard = shared.state.lock().unwrap();
    let chunk_drop_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let p0 = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
        let p1 = Instant::now();
        if tracker.overlap(p0, p1).is_zero() {
            break;
        }
        assert!(
            Instant::now() < chunk_drop_deadline,
            "PacingSleepGuard stayed active across shared.state.lock() contention"
        );
    }

    // Keep holding the lock for 25 ms and verify none of this contention is credited as pacing.
    let contend_start = Instant::now();
    std::thread::sleep(Duration::from_millis(25));
    let contend_end = Instant::now();
    assert_eq!(
        tracker.overlap(contend_start, contend_end),
        Duration::ZERO,
        "mutex contention between pacing chunks must never be counted as pacing sleep"
    );

    stop.store(true, Ordering::Relaxed);
    drop(lock_guard);
    assert!(matches!(
        handle.join().unwrap(),
        Err(EncodeError::Cancelled)
    ));
}
