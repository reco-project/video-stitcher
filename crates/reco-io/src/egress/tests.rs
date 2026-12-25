//! Deterministic, non-ignored unit tests for [`PacketTee`], [`LiveEgress`],
//! [`StreamMonitor`], keyframe-aligned overflow recovery, reconnect, and FLV audio.

use std::collections::VecDeque;
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use ffmpeg_next::{self as ffmpeg, Packet, Rational, Rescale, codec, format};

use super::ffmpeg_adapter::MediaPacer;
use super::rtmp::{NetworkSink, SilentAudio, validate_rtmp_tee};
use super::{
    EgressControl, EgressError, EgressOptions, FfmpegPacket, LiveEgress, LocalMuxer, OwnedPacket,
    OwnedParameters, PacketSink, PacketTee, StreamStatus, WriteContext,
};
use crate::ffmpeg::encoder::container::{ContainerPolicy, OutputColor};
use crate::ffmpeg::encoder::{EncodeError, EncoderConfig, VideoEncoder};
use crate::output::{AudioMuteControl, Container};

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
    finish_count: AtomicUsize,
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
    type Packet = FfmpegPacket;

    fn connect(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
        self.ctrl.connect_count.fetch_add(1, Ordering::AcqRel);
        if let Some(outcome) = self.ctrl.connect_outcomes.lock().unwrap().pop_front() {
            return outcome;
        }
        Ok(())
    }

    fn write(
        &mut self,
        packet: Self::Packet,
        _ctx: WriteContext,
        _control: &EgressControl,
    ) -> Result<(), EgressError> {
        self.maybe_pause();
        if let Some(err) = self.ctrl.write_failures.lock().unwrap().pop_front() {
            return Err(err);
        }
        match packet {
            FfmpegPacket::Video { packet, pts_us, .. } => {
                self.ctrl.received.lock().unwrap().push(RecordedPacket {
                    is_audio: false,
                    is_key: packet.as_packet().is_key(),
                    pts_us,
                });
            }
            FfmpegPacket::Audio { packet, .. } => {
                self.ctrl.received.lock().unwrap().push(RecordedPacket {
                    is_audio: true,
                    is_key: false,
                    pts_us: packet.as_packet().pts().unwrap_or(0),
                });
            }
        }
        Ok(())
    }

    fn flush(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
        self.ctrl.flush_count.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn finish(&mut self, _control: &EgressControl) -> Result<(), EgressError> {
        self.ctrl.finish_count.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

fn push_video(
    live: &LiveEgress<FfmpegPacket>,
    packet: OwnedPacket,
    src_tb: Rational,
    is_key: bool,
    pts_us: i64,
    duration_us: i64,
) -> bool {
    let (pkt, meta) = FfmpegPacket::video(packet, src_tb, is_key, pts_us, duration_us);
    live.try_push(pkt, meta)
}

fn push_audio(live: &LiveEgress<FfmpegPacket>, packet: OwnedPacket, src_tb: Rational) -> bool {
    let (pkt, meta) = FfmpegPacket::audio(packet, src_tb, false);
    live.try_push(pkt, meta)
}

fn synthetic_packet(pts_us: i64, key: bool) -> OwnedPacket {
    let mut pkt = Packet::copy(&[0xaa; 64]);
    pkt.set_pts(Some(pts_us));
    pkt.set_dts(Some(pts_us));
    pkt.set_duration(33_333);
    if key {
        pkt.set_flags(ffmpeg::packet::Flags::KEY);
    }
    OwnedPacket::new(pkt)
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
            packets.push(OwnedPacket::new(pkt.clone()));
        }
    }
    enc.send_eof().unwrap();
    let mut pkt = Packet::empty();
    while enc.receive_packet(&mut pkt).is_ok() {
        packets.push(OwnedPacket::new(pkt.clone()));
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
        AudioMuteControl::default(),
        Default::default(),
        None,
    )
    .unwrap();
    let (sink, ctrl) = MockSink::new();
    let live = LiveEgress::spawn(
        sink,
        EgressOptions {
            max_queue_packets: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();

    let mut tee = PacketTee::new(local, live, true, false, AudioMuteControl::default());
    // Deliver packet 0 so the stream honestly transitions Connecting -> Live, then stall remote.
    {
        let mut copy = encoded[0].as_packet().clone();
        let pts = copy.pts().unwrap_or(0);
        tee.write_video(&mut copy, Rational(1, 1_000_000), pts, 33_333)
            .unwrap();
    }
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    ctrl.pause();

    let start = Instant::now();
    for pkt in &encoded[1..] {
        let mut copy = pkt.as_packet().clone();
        let pts = copy.pts().unwrap_or(0);
        tee.write_video(&mut copy, Rational(1, 1_000_000), pts, 33_333)
            .unwrap();
    }
    // Writing all remaining packets synchronously to local master while remote is blocked must be instant.
    assert!(start.elapsed() < Duration::from_secs(1));
    assert!(monitor.dropped_packets() > 0);
    assert!(matches!(monitor.status(), StreamStatus::Degraded { .. }));

    // Unblock remote so finish drains cleanly.
    ctrl.resume();
    tee.finish().unwrap();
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
        AudioMuteControl::default(),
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
            max_queue_packets: 4,
            max_reconnect_attempts: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();
    let mut tee = PacketTee::new(local, live, true, false, AudioMuteControl::default());
    for pkt in &encoded {
        let mut copy = pkt.as_packet().clone();
        let pts = copy.pts().unwrap_or(0);
        tee.write_video(&mut copy, Rational(1, 1_000_000), pts, 33_333)
            .unwrap();
    }
    tee.finish().unwrap();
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
            max_queue_packets: 3,
            max_queue_age: None,
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();

    // Deliver initial packet 0 (keyframe) to enter Live, then pause on packet 1 (keyframe).
    assert!(push_video(
        &live,
        synthetic_packet(0, true),
        Rational(1, 1_000_000),
        true,
        0,
        33_333
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

    ctrl.pause();
    assert!(push_video(
        &live,
        synthetic_packet(50, true),
        Rational(1, 1_000_000),
        true,
        50,
        33_333
    ));
    ctrl.wait_until_paused();

    // Fill all 3 queue slots (frames 1, 2, 3), then overflow with 4, 5, audio, and 6.
    for i in 1..=3 {
        assert!(push_video(
            &live,
            synthetic_packet(i * 100, false),
            Rational(1, 1_000_000),
            false,
            i * 100,
            33_333
        ));
    }
    assert!(!push_video(
        &live,
        synthetic_packet(400, false),
        Rational(1, 1_000_000),
        false,
        400,
        33_333
    ));
    assert!(!push_audio(
        &live,
        synthetic_packet(450, false),
        Rational(1, 1_000_000)
    ));
    assert!(!push_video(
        &live,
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

    // Unblock sink so queue drains completely (frames 0, 50, 100, 200, 300 received).
    ctrl.resume();
    let deadline = Instant::now() + Duration::from_secs(2);
    while ctrl.received_snapshot().len() < 5 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }

    // Even with an empty queue, non-keyframe frame 6 and audio MUST still be dropped until a keyframe arrives.
    assert!(!push_video(
        &live,
        synthetic_packet(600, false),
        Rational(1, 1_000_000),
        false,
        600,
        33_333
    ));
    assert!(!push_audio(
        &live,
        synthetic_packet(650, false),
        Rational(1, 1_000_000)
    ));

    // Keyframe 7 clears recovery state and resumes normal delivery (7, 8).
    assert!(push_video(
        &live,
        synthetic_packet(700, true),
        Rational(1, 1_000_000),
        true,
        700,
        33_333
    ));
    assert!(push_video(
        &live,
        synthetic_packet(800, false),
        Rational(1, 1_000_000),
        false,
        800,
        33_333
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    live.request_flush();
    assert_eq!(live.finish(), StreamStatus::Finished);
    assert!(ctrl.flush_count.load(Ordering::Acquire) >= 1);
    assert_eq!(ctrl.finish_count.load(Ordering::Acquire), 1);
    assert_eq!(monitor.dropped_packets(), 5);

    let received = ctrl.received_snapshot();
    let pts: Vec<_> = received.iter().map(|p| (p.pts_us, p.is_key)).collect();
    assert_eq!(
        pts,
        vec![
            (0, true),
            (50, true),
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
    let mut live = LiveEgress::spawn(
        sink,
        EgressOptions {
            max_queue_packets: 8,
            max_queue_age: None,
            max_reconnect_attempts: Some(2),
            initial_reconnect_backoff: Duration::from_millis(10),
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();

    // Deliver initial packet to enter Live, then inject failure on the next write.
    assert!(push_video(
        &live,
        synthetic_packet(0, true),
        Rational(1, 1_000_000),
        true,
        0,
        33_333
    ));
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));

    ctrl.write_failures
        .lock()
        .unwrap()
        .push_back(EgressError::Transport("broken pipe".into()));
    ctrl.pause();
    // Packet 50 enters paused write and will fail -> triggers reconnect; packet 100 (non-key)
    // must be skipped, packet 200 (key) and 300 (P) delivered after reconnect.
    push_video(
        &live,
        synthetic_packet(50, true),
        Rational(1, 1_000_000),
        true,
        50,
        33_333,
    );
    ctrl.wait_until_paused();
    push_video(
        &live,
        synthetic_packet(100, false),
        Rational(1, 1_000_000),
        false,
        100,
        33_333,
    );
    push_video(
        &live,
        synthetic_packet(200, true),
        Rational(1, 1_000_000),
        true,
        200,
        33_333,
    );
    push_video(
        &live,
        synthetic_packet(300, false),
        Rational(1, 1_000_000),
        false,
        300,
        33_333,
    );
    ctrl.resume();

    let deadline = Instant::now() + Duration::from_secs(2);
    while ctrl.received_snapshot().len() < 3 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for post-reconnect packets; status={:?}",
            monitor.status()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Live));
    assert_eq!(live.finish(), StreamStatus::Finished);
    assert_eq!(ctrl.connect_count.load(Ordering::Acquire), 2);
    assert_eq!(monitor.dropped_packets(), 1);
    let received: Vec<_> = ctrl
        .received_snapshot()
        .into_iter()
        .map(|p| (p.pts_us, p.is_key))
        .collect();
    assert_eq!(received, vec![(0, true), (200, true), (300, false)]);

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
            max_reconnect_attempts: Some(5),
            initial_reconnect_backoff: Duration::from_secs(5),
            interrupted: Some(flag.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();
    wait_for_status(&monitor, |s| {
        matches!(s, StreamStatus::Reconnecting { attempt: 1, .. })
    });
    let start = Instant::now();
    flag.store(true, Ordering::Relaxed);
    wait_for_status(&monitor, |s| matches!(s, StreamStatus::Cancelled));
    assert_eq!(live.finish(), StreamStatus::Cancelled);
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
        AudioMuteControl::default(),
        Default::default(),
        None,
    )
    .unwrap();
    let flv_sink = NetworkSink::new(
        tee_flv.to_string_lossy().into_owned(),
        ContainerPolicy::for_container(Container::Flv),
        OutputColor::default(),
        Rational(30, 1),
        false,
        OwnedParameters::copy_from(params.as_params()),
        None,
        true,
        AudioMuteControl::default(),
    );
    let live = LiveEgress::spawn(
        flv_sink,
        EgressOptions {
            require_initial_keyframe: false,
            network_timeout: Duration::from_secs(5),
            finish_timeout: Duration::from_secs(5),
            ..Default::default()
        },
    )
    .unwrap();
    let monitor = live.monitor();
    let mut tee = PacketTee::new(local, live, true, false, AudioMuteControl::default());
    for pkt in &encoded {
        let mut copy = pkt.as_packet().clone();
        let pts = copy.pts().unwrap_or(0);
        tee.write_video(&mut copy, Rational(1, 1_000_000), pts, 33_333)
            .unwrap();
    }
    tee.finish().unwrap();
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
        AudioMuteControl::default(),
        Default::default(),
        None,
    )
    .unwrap();
    let flv_copy = NetworkSink::new(
        copy_flv.to_string_lossy().into_owned(),
        ContainerPolicy::for_container(Container::Flv),
        OutputColor::default(),
        Rational(30, 1),
        false,
        OwnedParameters::copy_from(params.as_params()),
        Some((OwnedParameters::copy_from(&aac_params), Rational(1, 44_100))),
        false,
        AudioMuteControl::default(),
    );
    let live_copy = LiveEgress::spawn(
        flv_copy,
        EgressOptions {
            require_initial_keyframe: false,
            network_timeout: Duration::from_secs(5),
            finish_timeout: Duration::from_secs(5),
            ..Default::default()
        },
    )
    .unwrap();
    let mon_copy = live_copy.monitor();
    let mut tee_copy = PacketTee::new(
        local_copy,
        live_copy,
        true,
        false,
        AudioMuteControl::default(),
    );
    let mut a_cursor = 0usize;
    let a_tb = Rational(1, 44_100);
    for pkt in encoded.iter().take(10) {
        let mut copy = pkt.as_packet().clone();
        let pts = copy.pts().unwrap_or(0);
        while a_cursor < aac_packets.len() {
            let a_us = aac_packets[a_cursor]
                .dts()
                .or_else(|| aac_packets[a_cursor].pts())
                .unwrap_or(0)
                .rescale(a_tb, (1, 1_000_000));
            if a_us > pts {
                break;
            }
            let mut a_copy = aac_packets[a_cursor].clone();
            tee_copy.write_audio(&mut a_copy, a_tb).unwrap();
            a_cursor += 1;
        }
        tee_copy
            .write_video(&mut copy, Rational(1, 1_000_000), pts, 33_333)
            .unwrap();
    }
    for pkt in &aac_packets[a_cursor..] {
        let mut copy = pkt.clone();
        tee_copy.write_audio(&mut copy, a_tb).unwrap();
    }
    tee_copy.finish().unwrap();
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
            AudioMuteControl::default(),
            Default::default(),
            None,
        )
        .unwrap();
        let ctrl = Arc::new(MockControl::default());
        let live = LiveEgress::spawn(MockSink { ctrl }, EgressOptions::default()).unwrap();
        let mut tee = PacketTee::new(local, live, true, true, AudioMuteControl::default());
        let t0 = Instant::now();
        for (i, pkt) in encoded.iter().take(4).enumerate() {
            let mut copy = pkt.as_packet().clone();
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
        tee.finish().unwrap();
    }

    // 2. Bounded drain timeout stops finish() against a trickle sink instead of waiting for every queued packet.
    {
        struct TrickleSink;
        impl PacketSink for TrickleSink {
            type Packet = FfmpegPacket;
            fn connect(&mut self, _: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
            fn write(
                &mut self,
                _: Self::Packet,
                _: WriteContext,
                _: &EgressControl,
            ) -> Result<(), EgressError> {
                std::thread::sleep(Duration::from_millis(40));
                Ok(())
            }
            fn finish(&mut self, _: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
        }
        let mut live = LiveEgress::spawn(
            TrickleSink,
            EgressOptions {
                max_queue_packets: 32,
                network_timeout: Duration::from_millis(90),
                finish_timeout: Duration::from_millis(90),
                max_reconnect_attempts: Some(0),
                ..Default::default()
            },
        )
        .unwrap();
        for (i, pkt) in encoded.iter().cycle().take(20).enumerate() {
            let pts_us = i as i64 * 33_333;
            push_video(
                &live,
                OwnedPacket::new(pkt.as_packet().clone()),
                Rational(1, 1_000_000),
                i % 4 == 0,
                pts_us,
                33_333,
            );
        }
        let t0 = Instant::now();
        let status = live.finish();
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
            type Packet = FfmpegPacket;
            fn connect(&mut self, _: &EgressControl) -> Result<(), EgressError> {
                panic!("simulated transport panic");
            }
            fn write(
                &mut self,
                _: Self::Packet,
                _: WriteContext,
                _: &EgressControl,
            ) -> Result<(), EgressError> {
                Ok(())
            }
            fn finish(&mut self, _: &EgressControl) -> Result<(), EgressError> {
                Ok(())
            }
        }
        let mut live = LiveEgress::spawn(PanickingSink, EgressOptions::default()).unwrap();
        let status = live.finish();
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
            AudioMuteControl::default(),
            Default::default(),
            None,
        )
        .unwrap();
        let src_tb = Rational(1, 90_000);
        for (i, pkt) in encoded.iter().take(4).enumerate() {
            let mut copy = pkt.as_packet().clone();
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
            AudioMuteControl::default(),
            Default::default(),
            None,
        )
        .unwrap();
        let interrupted = Arc::new(AtomicBool::new(false));
        let (sink, _ctrl) = MockSink::new();
        let live = LiveEgress::spawn(
            sink,
            EgressOptions {
                interrupted: Some(interrupted.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let mut tee = PacketTee::new(local, live, true, true, AudioMuteControl::default());
        for (i, pkt) in encoded.iter().take(6).enumerate() {
            if i == 2 {
                interrupted.store(true, Ordering::Relaxed);
            }
            let mut copy = pkt.as_packet().clone();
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
        tee.finish().unwrap();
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
            AudioMuteControl::default(),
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
                max_queue_packets: 2,
                max_queue_age: None,
                max_reconnect_attempts: Some(2),
                initial_reconnect_backoff: Duration::from_millis(5),
                ..Default::default()
            },
        )
        .unwrap();
        let tb = Rational(1, 1_000_000);
        // Packet 0 enters write and pauses before failing.
        assert!(push_video(
            &live,
            OwnedPacket::new(encoded[0].as_packet().clone()),
            tb,
            true,
            0,
            33_333
        ));
        ctrl.wait_until_paused();

        // Fill queue with [K1(100), P2(200)], then overflow P3(300) so awaiting_keyframe = true.
        assert!(push_video(
            &live,
            OwnedPacket::new(encoded[0].as_packet().clone()),
            tb,
            true,
            100,
            33_333
        ));
        assert!(push_video(
            &live,
            OwnedPacket::new(encoded[1].as_packet().clone()),
            tb,
            false,
            200,
            33_333
        ));
        assert!(!push_video(
            &live,
            OwnedPacket::new(encoded[2].as_packet().clone()),
            tb,
            false,
            300,
            33_333
        ));

        // Release failing write 0 -> triggers reconnect while [K1(100), P2(200)] remain queued.
        ctrl.resume();
        let deadline = Instant::now() + Duration::from_secs(2);
        while ctrl.received_snapshot().len() < 2 {
            assert!(Instant::now() < deadline, "timed out waiting for [K1, P2]");
            std::thread::sleep(Duration::from_millis(2));
        }

        // P4(400) arrives after missing P3(300): must still be dropped until K2(500).
        assert!(!push_video(
            &live,
            OwnedPacket::new(encoded[3].as_packet().clone()),
            tb,
            false,
            400,
            33_333
        ));
        assert!(push_video(
            &live,
            OwnedPacket::new(encoded[0].as_packet().clone()),
            tb,
            true,
            500,
            33_333
        ));
        assert_eq!(live.finish(), StreamStatus::Finished);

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
    let control = EgressControl::new(Duration::from_secs(3), None);
    let mut sink = NetworkSink::new(
        url,
        ContainerPolicy::for_container(Container::Flv),
        OutputColor::default(),
        Rational(30, 1),
        false,
        params,
        None,
        true,
        AudioMuteControl::default(),
    );
    let err = sink
        .connect(&control)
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

    let interrupted = Arc::new(AtomicBool::new(false));
    let control = EgressControl::new(Duration::from_secs(5), Some(Arc::clone(&interrupted)));
    let closed_lock = Arc::new(Mutex::new(false));
    let tracker = PacingTracker::new();
    let mut pacer = MediaPacer::default();
    // Anchor origin at pts = 0.
    pacer.pace(0, &control, || false, Some(&tracker)).unwrap();

    let worker_control = control.clone();
    let worker_lock = Arc::clone(&closed_lock);
    let worker_tracker = tracker.clone();
    let t_start = Instant::now();
    let handle = std::thread::spawn(move || {
        // 200 ms target spans multiple 20 ms sleep chunks.
        pacer.pace(
            200_000,
            &worker_control,
            || *worker_lock.lock().unwrap(),
            Some(&worker_tracker),
        )
    });

    // Wait until the first 20 ms sleep chunk begins.
    let deadline = Instant::now() + Duration::from_secs(2);
    while tracker.overlap(t_start, Instant::now()).is_zero() {
        assert!(Instant::now() < deadline, "pacer never entered first sleep");
        std::thread::sleep(Duration::from_millis(1));
    }

    // Hold `closed_lock` across the chunk boundary so the pacer blocks between chunk 1 and chunk 2.
    // The sleep guard must drop BEFORE invoking `is_closed()`.
    let lock_guard = closed_lock.lock().unwrap();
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
            "PacingSleepGuard stayed active across closed_lock contention"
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

    interrupted.store(true, Ordering::Relaxed);
    drop(lock_guard);
    assert!(matches!(
        handle.join().unwrap(),
        Err(EncodeError::Cancelled)
    ));
}

fn encode_aac_tone_packets(
    sample_rate: u32,
    frame_count: usize,
) -> (codec::Parameters, Vec<Packet>) {
    let aac_codec = ffmpeg::encoder::find(codec::Id::AAC).expect("AAC encoder");
    let mut enc = codec::context::Context::new_with_codec(aac_codec)
        .encoder()
        .audio()
        .unwrap();
    enc.set_rate(sample_rate as i32);
    enc.set_format(ffmpeg::format::Sample::F32(
        ffmpeg::format::sample::Type::Planar,
    ));
    enc.set_channel_layout(ffmpeg::ChannelLayout::STEREO);
    enc.set_bit_rate(128_000);
    enc.set_time_base(Rational(1, sample_rate as i32));
    enc.set_flags(codec::Flags::GLOBAL_HEADER);
    let mut enc = enc.open().unwrap();
    let params = codec::Parameters::from(&enc);

    let mut frame = ffmpeg::frame::Audio::new(
        ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Planar),
        1024,
        ffmpeg::ChannelLayout::STEREO,
    );
    frame.set_rate(sample_rate);
    let mut packets = Vec::new();
    for f in 0..frame_count {
        for plane in 0..frame.planes() {
            let bytes = frame.data_mut(plane);
            for (i, chunk) in bytes.chunks_exact_mut(4).enumerate() {
                let sample_idx = (f * 1024 + i) as f32;
                let sample =
                    (sample_idx * 440.0 * std::f32::consts::TAU / sample_rate as f32).sin() * 0.5;
                chunk.copy_from_slice(&sample.to_ne_bytes());
            }
        }
        frame.set_pts(Some((f * 1024) as i64));
        enc.send_frame(&frame).unwrap();
        let mut pkt = Packet::empty();
        while enc.receive_packet(&mut pkt).is_ok() {
            packets.push(pkt.clone());
        }
    }
    enc.send_eof().unwrap();
    let mut pkt = Packet::empty();
    while enc.receive_packet(&mut pkt).is_ok() {
        packets.push(pkt.clone());
    }
    (params, packets)
}

/// Decode all audio packets from `path` using FFmpeg's decoder and return mono f32 samples
/// plus the packet DTS sequence (to verify monotonicity) and total audio duration in us.
fn decode_audio_stats(path: &Path) -> Option<(Vec<f32>, Vec<i64>, i64)> {
    let mut ictx = format::input(path).unwrap();
    let stream = ictx.streams().best(ffmpeg::media::Type::Audio)?;
    let (idx, tb) = (stream.index(), stream.time_base());
    let mut dec = codec::context::Context::from_parameters(stream.parameters())
        .unwrap()
        .decoder()
        .audio()
        .unwrap();
    let mut resampler = ffmpeg::software::resampling::context::Context::get(
        dec.format(),
        dec.channel_layout(),
        dec.rate(),
        ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
        ffmpeg::ChannelLayout::MONO,
        48_000,
    )
    .unwrap();

    let mut samples = Vec::new();
    let mut dts_list = Vec::new();
    let mut max_end_us = 0i64;
    let mut drain = |dec: &mut ffmpeg::decoder::Audio, out_samples: &mut Vec<f32>| {
        let mut decoded = ffmpeg::frame::Audio::empty();
        while dec.receive_frame(&mut decoded).is_ok() {
            let mut resampled = ffmpeg::frame::Audio::empty();
            resampler.run(&decoded, &mut resampled).unwrap();
            let count = resampled.samples();
            let data = &resampled.data(0)[..count * 4];
            for chunk in data.chunks_exact(4) {
                out_samples.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
    };

    for (s, pkt) in ictx.packets() {
        if s.index() != idx {
            continue;
        }
        if let Some(dts) = pkt.dts() {
            dts_list.push(dts);
        }
        if let Some(pts) = pkt.pts() {
            let end_us = (pts + pkt.duration().max(0)).rescale(tb, (1, 1_000_000));
            max_end_us = max_end_us.max(end_us);
        }
        dec.send_packet(&pkt).unwrap();
        drain(&mut dec, &mut samples);
    }
    dec.send_eof().unwrap();
    drain(&mut dec, &mut samples);
    Some((samples, dts_list, max_end_us))
}

fn peak_and_rms(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += f64::from(s) * f64::from(s);
    }
    (peak, (sum_sq / samples.len() as f64).sqrt() as f32)
}

#[test]
fn independent_static_and_runtime_mute_controls_verified_by_ffmpeg_decode() {
    crate::init();
    let dir = tempfile::tempdir().unwrap();
    let (v_params, v_packets) = encode_h264_packets(60, 15);
    let (a_params, a_packets) = encode_aac_tone_packets(48_000, 96);
    let a_tb = Rational(1, 48_000);
    let v_tb = Rational(1, 1_000_000);
    let video_end_us = 60 * 33_333;

    // 1. Static local_muted = true, live_muted = false:
    //    Local MP4 omits audio completely; live FLV has full audible audio.
    {
        let local_mp4 = dir.path().join("mute_local.mp4");
        let live_flv = dir.path().join("mute_local_live.flv");
        let mute = AudioMuteControl::new(true, false);
        let local = LocalMuxer::open(
            &local_mp4,
            Container::Mp4,
            v_params.as_params(),
            Rational(30, 1),
            false,
            None,
            mute.clone(),
            Default::default(),
            None,
        )
        .unwrap();
        let flv_sink = NetworkSink::new(
            live_flv.to_string_lossy().into_owned(),
            ContainerPolicy::for_container(Container::Flv),
            OutputColor::default(),
            Rational(30, 1),
            false,
            OwnedParameters::copy_from(v_params.as_params()),
            Some((OwnedParameters::copy_from(&a_params), a_tb)),
            true,
            mute.clone(),
        );
        let live = LiveEgress::spawn(
            flv_sink,
            EgressOptions {
                max_queue_packets: 256,
                require_initial_keyframe: false,
                network_timeout: Duration::from_secs(5),
                finish_timeout: Duration::from_secs(5),
                ..Default::default()
            },
        )
        .unwrap();
        let mon = live.monitor();
        let mut tee = PacketTee::new(local, live, true, false, mute);
        let mut a_cursor = 0usize;
        for pkt in &v_packets {
            let mut copy = pkt.as_packet().clone();
            let pts = copy.pts().unwrap_or(0);
            while a_cursor < a_packets.len() {
                let a_us = a_packets[a_cursor]
                    .dts()
                    .or_else(|| a_packets[a_cursor].pts())
                    .unwrap_or(0)
                    .rescale(a_tb, v_tb);
                if a_us > pts {
                    break;
                }
                let mut a_copy = a_packets[a_cursor].clone();
                tee.write_audio(&mut a_copy, a_tb).unwrap();
                a_cursor += 1;
            }
            tee.write_video(&mut copy, v_tb, pts, 33_333).unwrap();
        }
        for pkt in &a_packets[a_cursor..] {
            let mut copy = pkt.clone();
            tee.write_audio(&mut copy, a_tb).unwrap();
        }
        tee.finish().unwrap();
        assert_eq!(mon.status(), StreamStatus::Finished);

        assert!(
            decode_audio_stats(&local_mp4).is_none(),
            "statically local-muted MP4 must omit audio stream"
        );
        let (live_samples, live_dts, _) =
            decode_audio_stats(&live_flv).expect("live FLV must have audible audio");
        assert!(live_dts.windows(2).all(|w| w[1] >= w[0]));
        let (peak, rms) = peak_and_rms(&live_samples);
        assert!(
            peak > 0.25 && rms > 0.15,
            "live audio too quiet: peak={peak}, rms={rms}"
        );
    }

    // 2. Static local_muted = false, live_muted = true:
    //    Local MP4 has full audible audio; live FLV has silent AAC matching video duration (peak == 0.0).
    {
        let local_mp4 = dir.path().join("mute_live_local.mp4");
        let live_flv = dir.path().join("mute_live.flv");
        let mute = AudioMuteControl::new(false, true);
        let local = LocalMuxer::open(
            &local_mp4,
            Container::Mp4,
            v_params.as_params(),
            Rational(30, 1),
            false,
            Some((&a_params, a_tb)),
            mute.clone(),
            Default::default(),
            None,
        )
        .unwrap();
        let flv_sink = NetworkSink::new(
            live_flv.to_string_lossy().into_owned(),
            ContainerPolicy::for_container(Container::Flv),
            OutputColor::default(),
            Rational(30, 1),
            false,
            OwnedParameters::copy_from(v_params.as_params()),
            None,
            true,
            mute.clone(),
        );
        let live = LiveEgress::spawn(
            flv_sink,
            EgressOptions {
                max_queue_packets: 256,
                require_initial_keyframe: false,
                network_timeout: Duration::from_secs(5),
                finish_timeout: Duration::from_secs(5),
                ..Default::default()
            },
        )
        .unwrap();
        let mon = live.monitor();
        let mut tee = PacketTee::new(local, live, true, false, mute);
        let mut a_cursor = 0usize;
        for pkt in &v_packets {
            let mut copy = pkt.as_packet().clone();
            let pts = copy.pts().unwrap_or(0);
            while a_cursor < a_packets.len() {
                let a_us = a_packets[a_cursor]
                    .dts()
                    .or_else(|| a_packets[a_cursor].pts())
                    .unwrap_or(0)
                    .rescale(a_tb, v_tb);
                if a_us > pts {
                    break;
                }
                let mut a_copy = a_packets[a_cursor].clone();
                tee.write_audio(&mut a_copy, a_tb).unwrap();
                a_cursor += 1;
            }
            tee.write_video(&mut copy, v_tb, pts, 33_333).unwrap();
        }
        for pkt in &a_packets[a_cursor..] {
            let mut copy = pkt.clone();
            tee.write_audio(&mut copy, a_tb).unwrap();
        }
        tee.finish().unwrap();
        assert_eq!(mon.status(), StreamStatus::Finished);

        let (local_samples, local_dts, _) =
            decode_audio_stats(&local_mp4).expect("local MP4 must keep full audio");
        assert!(local_dts.windows(2).all(|w| w[1] >= w[0]));
        let (local_peak, local_rms) = peak_and_rms(&local_samples);
        assert!(
            local_peak > 0.25 && local_rms > 0.15,
            "local audio too quiet: peak={local_peak}, rms={local_rms}"
        );

        let (live_samples, live_dts, live_end_us) =
            decode_audio_stats(&live_flv).expect("live FLV must have silent AAC track");
        assert!(live_dts.windows(2).all(|w| w[1] >= w[0]));
        assert!(
            live_end_us >= video_end_us - 80_000,
            "silent FLV audio duration too short: {live_end_us} vs {video_end_us}"
        );
        let (live_peak, _) = peak_and_rms(&live_samples);
        assert_eq!(live_peak, 0.0, "muted live FLV leaked non-zero audio");
    }

    // 3. Runtime dynamic mute toggle on live Copy AAC stream (and independently on LocalMuxer):
    //    Toggle live muted ON mid-stream -> exact silence in middle segment -> toggle OFF -> audible restored,
    //    strict monotonic DTS throughout, while local recording stays fully audible.
    {
        let local_mp4 = dir.path().join("dyn_live_local.mp4");
        let live_flv = dir.path().join("dyn_live.flv");
        let mute = AudioMuteControl::new(false, false);
        let local = LocalMuxer::open(
            &local_mp4,
            Container::Mp4,
            v_params.as_params(),
            Rational(30, 1),
            false,
            Some((&a_params, a_tb)),
            mute.clone(),
            Default::default(),
            None,
        )
        .unwrap();
        let control = EgressControl::new(Duration::from_secs(5), None);
        let mut flv_sink = NetworkSink::new(
            live_flv.to_string_lossy().into_owned(),
            ContainerPolicy::for_container(Container::Flv),
            OutputColor::default(),
            Rational(30, 1),
            false,
            OwnedParameters::copy_from(v_params.as_params()),
            Some((OwnedParameters::copy_from(&a_params), a_tb)),
            true,
            mute.clone(),
        );
        flv_sink.connect(&control).unwrap();
        let mut local = local;
        // 96 AAC packets (~2.0s): [0..30) unmuted, [30..66) live muted, [66..96) unmuted again.
        let mut a_cursor = 0usize;
        for pkt in &v_packets {
            let mut v_local = pkt.as_packet().clone();
            let v_live = pkt.as_packet().clone();
            let pts = v_local.pts().unwrap_or(0);
            while a_cursor < a_packets.len() {
                let a_us = a_packets[a_cursor]
                    .dts()
                    .or_else(|| a_packets[a_cursor].pts())
                    .unwrap_or(0)
                    .rescale(a_tb, v_tb);
                if a_us > pts {
                    break;
                }
                mute.set_live_muted((30..66).contains(&a_cursor));
                let mut a_local = a_packets[a_cursor].clone();
                let (a_pkt, a_meta) = FfmpegPacket::audio(
                    OwnedPacket::new(a_packets[a_cursor].clone()),
                    a_tb,
                    mute.is_live_muted(),
                );
                local.write_audio(&mut a_local, a_tb).unwrap();
                flv_sink
                    .write(
                        a_pkt,
                        WriteContext {
                            meta: a_meta,
                            discontinuity: false,
                            queue_age: Duration::ZERO,
                        },
                        &control,
                    )
                    .unwrap();
                a_cursor += 1;
            }
            local.write_video(&mut v_local, v_tb, 33_333).unwrap();
            let is_key = v_live.is_key();
            let (v_pkt, v_meta) =
                FfmpegPacket::video(OwnedPacket::new(v_live), v_tb, is_key, pts, 33_333);
            flv_sink
                .write(
                    v_pkt,
                    WriteContext {
                        meta: v_meta,
                        discontinuity: false,
                        queue_age: Duration::ZERO,
                    },
                    &control,
                )
                .unwrap();
        }
        for (i, pkt) in a_packets.iter().enumerate().skip(a_cursor) {
            mute.set_live_muted((30..66).contains(&i));
            let mut a_local = pkt.clone();
            let (a_pkt, a_meta) =
                FfmpegPacket::audio(OwnedPacket::new(pkt.clone()), a_tb, mute.is_live_muted());
            local.write_audio(&mut a_local, a_tb).unwrap();
            flv_sink
                .write(
                    a_pkt,
                    WriteContext {
                        meta: a_meta,
                        discontinuity: false,
                        queue_age: Duration::ZERO,
                    },
                    &control,
                )
                .unwrap();
        }
        local.finish().unwrap();
        flv_sink.finish(&control).unwrap();

        let (live_samples, live_dts, _) =
            decode_audio_stats(&live_flv).expect("dynamic live FLV must decode");
        assert!(
            live_dts.windows(2).all(|w| w[1] > w[0]),
            "live DTS must stay strictly monotonic across runtime mute toggles"
        );
        assert_eq!(live_dts.len(), a_packets.len());
        // Skip MDCT crossfade boundary (2 packets on each side):
        // Early [5..25) audible, middle [35..60) exact zero silence, late [70..90) audible again.
        let (early_peak, _) = peak_and_rms(&live_samples[5 * 1024..25 * 1024]);
        let (mid_peak, _) = peak_and_rms(&live_samples[35 * 1024..60 * 1024]);
        let (late_peak, _) = peak_and_rms(&live_samples[70 * 1024..90 * 1024]);
        assert!(
            early_peak > 0.25,
            "early live segment must be audible: {early_peak}"
        );
        assert_eq!(
            mid_peak, 0.0,
            "runtime-muted live middle segment must be silent"
        );
        assert!(
            late_peak > 0.25,
            "unmuted live tail must restore audio: {late_peak}"
        );

        // Local MP4 must remain fully audible across the middle window where live was muted.
        let (local_samples, local_dts, _) = decode_audio_stats(&local_mp4).unwrap();
        assert!(local_dts.windows(2).all(|w| w[1] > w[0]));
        let (local_mid_peak, _) = peak_and_rms(&local_samples[35 * 1024..60 * 1024]);
        assert!(
            local_mid_peak > 0.25,
            "local recording must stay audible while live is muted: {local_mid_peak}"
        );
    }

    // 4. Runtime dynamic mute toggle on LocalMuxer mutes local middle segment without corrupting DTS.
    {
        let local_mp4 = dir.path().join("dyn_local.mp4");
        let mute = AudioMuteControl::new(false, false);
        let mut local = LocalMuxer::open(
            &local_mp4,
            Container::Mp4,
            v_params.as_params(),
            Rational(30, 1),
            false,
            Some((&a_params, a_tb)),
            mute.clone(),
            Default::default(),
            None,
        )
        .unwrap();
        for pkt in &v_packets {
            let mut copy = pkt.as_packet().clone();
            local.write_video(&mut copy, v_tb, 33_333).unwrap();
        }
        for (i, pkt) in a_packets.iter().enumerate() {
            mute.set_local_muted((30..66).contains(&i));
            let mut copy = pkt.clone();
            local.write_audio(&mut copy, a_tb).unwrap();
        }
        local.finish().unwrap();

        let (samples, dts, _) = decode_audio_stats(&local_mp4).unwrap();
        assert!(dts.windows(2).all(|w| w[1] > w[0]));
        let (early_peak, _) = peak_and_rms(&samples[5 * 1024..25 * 1024]);
        let (mid_peak, _) = peak_and_rms(&samples[35 * 1024..60 * 1024]);
        let (late_peak, _) = peak_and_rms(&samples[70 * 1024..90 * 1024]);
        assert!(early_peak > 0.25);
        assert_eq!(mid_peak, 0.0);
        assert!(late_peak > 0.25);
    }
}

#[test]
fn aac_lc_extradata_semantic_compatibility_accepts_2byte_and_rejects_sbr() {
    use super::rtmp::aac_lc_extradata_compatible;

    // 48 kHz stereo AAC-LC: 2-byte MPEG-TS ADTS-to-ASC vs FFmpeg 5-byte explicit-SBR-off.
    let asc_2 = [0x11, 0x90];
    let asc_5 = [0x11, 0x90, 0x56, 0xe5, 0x00];
    assert!(aac_lc_extradata_compatible(&asc_2, &asc_5));
    assert!(aac_lc_extradata_compatible(&asc_5, &asc_2));
    assert!(aac_lc_extradata_compatible(&asc_2, &asc_2));
    assert!(aac_lc_extradata_compatible(&asc_5, &asc_5));

    // Reject explicit SBR present (`sbrPresentFlag = 1`), HE-AAC object type 5, 960-sample
    // frames, mismatched sample rate (44.1 kHz), and mismatched channel count (mono).
    assert!(!aac_lc_extradata_compatible(
        &[0x11, 0x90, 0x56, 0xe5, 0x80],
        &asc_5
    ));
    assert!(!aac_lc_extradata_compatible(
        &[0x2b, 0x92, 0x08, 0x00],
        &asc_5
    ));
    assert!(!aac_lc_extradata_compatible(&[0x11, 0x94], &asc_5));
    assert!(!aac_lc_extradata_compatible(&[0x12, 0x10], &asc_5));
    assert!(!aac_lc_extradata_compatible(&[0x11, 0x88], &asc_5));
    assert!(!aac_lc_extradata_compatible(&[], &asc_5));
}

#[test]
fn mpegts_remuxed_2byte_aac_live_mute_and_positive_delay_never_stall_flv_video() {
    crate::init();
    let dir = tempfile::tempdir().unwrap();
    let raw_mp4 = dir.path().join("src.mp4");
    let ts_path = dir.path().join("mid.ts");
    let remux_mp4 = dir.path().join("remux_2byte.mp4");

    // Generate 3.5 s 30 fps H.264 + 48 kHz stereo AAC, remux through MPEG-TS -> MP4 so
    // `aac_adtstoasc` produces 2-byte `[0x11, 0x90]` AAC-LC extradata.
    let st1 = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=3.5",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*440*t)|0.5*sin(2*PI*440*t):s=48000:d=3.5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-bf",
            "0",
            "-g",
            "15",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ])
        .arg(&raw_mp4)
        .status()
        .expect("ffmpeg generate fixture");
    assert!(st1.success());

    let st2 = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&raw_mp4)
        .args(["-c", "copy", "-f", "mpegts"])
        .arg(&ts_path)
        .status()
        .expect("ffmpeg remux to mpegts");
    assert!(st2.success());

    let st3 = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(&ts_path)
        .args(["-c", "copy", "-bsf:a", "aac_adtstoasc"])
        .arg(&remux_mp4)
        .status()
        .expect("ffmpeg remux to mp4");
    assert!(st3.success());

    // Read remuxed audio stream and assert 2-byte `[0x11, 0x90]` extradata.
    let mut ictx = format::input(&remux_mp4).unwrap();
    let v_stream = ictx.streams().best(ffmpeg::media::Type::Video).unwrap();
    let a_stream = ictx.streams().best(ffmpeg::media::Type::Audio).unwrap();
    let (v_idx, v_tb) = (v_stream.index(), v_stream.time_base());
    let (a_idx, a_tb) = (a_stream.index(), a_stream.time_base());
    let v_params = v_stream.parameters().clone();
    let a_params = a_stream.parameters().clone();
    // SAFETY: `a_params` owns live `AVCodecParameters`.
    let extradata = unsafe {
        let raw = &*a_params.as_ptr();
        std::slice::from_raw_parts(raw.extradata, raw.extradata_size as usize).to_vec()
    };
    assert_eq!(
        extradata,
        vec![0x11, 0x90],
        "MPEG-TS remuxed AAC-LC must have 2-byte [0x11, 0x90] AudioSpecificConfig"
    );
    assert!(
        super::can_substitute_silence(&a_params),
        "2-byte [0x11, 0x90] AAC-LC must support silent packet substitution"
    );

    let mut v_pkts = Vec::new();
    let mut a_pkts = Vec::new();
    for (s, pkt) in ictx.packets() {
        if s.index() == v_idx {
            v_pkts.push(pkt);
        } else if s.index() == a_idx {
            a_pkts.push(pkt);
        }
    }
    assert!(v_pkts.len() >= 100 && a_pkts.len() >= 150);

    // Normalize packets to start at 0 in their stream time bases.
    let v0 = v_pkts[0].dts().or_else(|| v_pkts[0].pts()).unwrap_or(0);
    let a0 = a_pkts[0].dts().or_else(|| a_pkts[0].pts()).unwrap_or(0);
    for p in &mut v_pkts {
        if let Some(pts) = p.pts() {
            p.set_pts(Some(pts - v0));
        }
        if let Some(dts) = p.dts() {
            p.set_dts(Some(dts - v0));
        }
    }
    for p in &mut a_pkts {
        if let Some(pts) = p.pts() {
            p.set_pts(Some(pts - a0));
        }
        if let Some(dts) = p.dts() {
            p.set_dts(Some(dts - a0));
        }
    }

    // (a) Mute live for 2.0 s ([0.5 s, 2.5 s)) on 2-byte [0x11, 0x90] AAC-LC:
    //     FLV video output must never stall > 3 frames (100 ms) and audio must stay continuous silent AAC.
    {
        let out_flv = dir.path().join("remux_muted_2s.flv");
        let mute = AudioMuteControl::new(false, false);
        let control = EgressControl::new(Duration::from_secs(5), None);
        let mut sink = NetworkSink::new(
            out_flv.to_string_lossy().into_owned(),
            ContainerPolicy::for_container(Container::Flv),
            OutputColor::default(),
            Rational(30, 1),
            false,
            OwnedParameters::copy_from(&v_params),
            Some((OwnedParameters::copy_from(&a_params), a_tb)),
            true,
            mute.clone(),
        );
        sink.connect(&control).unwrap();

        let mut a_cursor = 0usize;
        let mut prev_len = sink.bytes_written();
        let mut stall_frames = 0usize;
        let mut max_stall_frames = 0usize;
        for vp in &v_pkts {
            let v_us = vp
                .dts()
                .or_else(|| vp.pts())
                .unwrap_or(0)
                .rescale(v_tb, (1, 1_000_000));
            while a_cursor < a_pkts.len() {
                let a_us = a_pkts[a_cursor]
                    .dts()
                    .or_else(|| a_pkts[a_cursor].pts())
                    .unwrap_or(0)
                    .rescale(a_tb, (1, 1_000_000));
                if a_us > v_us {
                    break;
                }
                mute.set_live_muted((500_000..2_500_000).contains(&a_us));
                let (ap, ameta) = FfmpegPacket::audio(
                    OwnedPacket::new(a_pkts[a_cursor].clone()),
                    a_tb,
                    mute.is_live_muted(),
                );
                sink.write(
                    ap,
                    WriteContext {
                        meta: ameta,
                        discontinuity: false,
                        queue_age: Duration::ZERO,
                    },
                    &control,
                )
                .unwrap();
                a_cursor += 1;
            }
            let v_copy = vp.clone();
            let is_key = v_copy.is_key();
            let (vpkt, vmeta) =
                FfmpegPacket::video(OwnedPacket::new(v_copy), v_tb, is_key, v_us, 33_333);
            sink.write(
                vpkt,
                WriteContext {
                    meta: vmeta,
                    discontinuity: false,
                    queue_age: Duration::ZERO,
                },
                &control,
            )
            .unwrap();
            let cur_len = sink.bytes_written();
            if cur_len > prev_len {
                prev_len = cur_len;
                stall_frames = 0;
            } else {
                stall_frames += 1;
                max_stall_frames = max_stall_frames.max(stall_frames);
            }
        }
        sink.finish(&control).unwrap();

        assert!(
            max_stall_frames <= 3,
            "FLV video stalled for {max_stall_frames} consecutive frames (>100 ms) during 2 s live mute"
        );
        let (samples, dts, _) =
            decode_audio_stats(&out_flv).expect("muted 2-byte AAC FLV must decode");
        assert!(
            dts.windows(2).all(|w| w[1] > w[0]),
            "FLV audio DTS must stay strictly monotonic"
        );
        assert_eq!(dts.len(), a_cursor);
        let (early_peak, _) = peak_and_rms(&samples[4_800..19_200]); // [0.10 s, 0.40 s)
        let (muted_peak, _) = peak_and_rms(&samples[33_600..110_400]); // [0.70 s, 2.30 s)
        let (late_peak, _) = peak_and_rms(&samples[129_600..153_600]); // [2.70 s, 3.20 s)
        assert!(
            early_peak > 0.25,
            "early segment must be audible: {early_peak}"
        );
        assert_eq!(
            muted_peak, 0.0,
            "2 s live-muted segment must be exact silence"
        );
        assert!(
            late_peak > 0.25,
            "tail after unmute must be audible: {late_peak}"
        );
    }

    // (b) ManualMs(2000) positive delay on live FLV:
    //     Initial 2.0 s of video must emit continuously with zero > 100 ms stalls, with silent AAC
    //     covering [0, 2.0 s) and delayed audible AAC starting at 2.0 s.
    {
        let out_flv = dir.path().join("delay_2000ms.flv");
        let mute = AudioMuteControl::new(false, false);
        let control = EgressControl::new(Duration::from_secs(5), None);
        let delay_us = 2_000_000i64;
        let delay_a = delay_us.rescale((1, 1_000_000), a_tb);
        let mut sink = NetworkSink::new(
            out_flv.to_string_lossy().into_owned(),
            ContainerPolicy::for_container(Container::Flv),
            OutputColor::default(),
            Rational(30, 1),
            false,
            OwnedParameters::copy_from(&v_params),
            Some((OwnedParameters::copy_from(&a_params), a_tb)),
            true,
            mute,
        )
        .with_leading_silence_limit_us(delay_us);
        sink.connect(&control).unwrap();

        let mut a_cursor = 0usize;
        let mut prev_len = sink.bytes_written();
        let mut stall_frames = 0usize;
        let mut max_stall_frames = 0usize;
        for vp in &v_pkts {
            let v_us = vp
                .dts()
                .or_else(|| vp.pts())
                .unwrap_or(0)
                .rescale(v_tb, (1, 1_000_000));
            while a_cursor < a_pkts.len() {
                let raw_a_us = a_pkts[a_cursor]
                    .dts()
                    .or_else(|| a_pkts[a_cursor].pts())
                    .unwrap_or(0)
                    .rescale(a_tb, (1, 1_000_000));
                let shifted_a_us = raw_a_us + delay_us;
                if shifted_a_us > v_us {
                    break;
                }
                let mut ap = a_pkts[a_cursor].clone();
                if let Some(pts) = ap.pts() {
                    ap.set_pts(Some(pts + delay_a));
                }
                if let Some(dts) = ap.dts() {
                    ap.set_dts(Some(dts + delay_a));
                }
                let (apkt, ameta) = FfmpegPacket::audio(OwnedPacket::new(ap), a_tb, false);
                sink.write(
                    apkt,
                    WriteContext {
                        meta: ameta,
                        discontinuity: false,
                        queue_age: Duration::ZERO,
                    },
                    &control,
                )
                .unwrap();
                a_cursor += 1;
            }
            let v_copy = vp.clone();
            let is_key = v_copy.is_key();
            let (vpkt, vmeta) =
                FfmpegPacket::video(OwnedPacket::new(v_copy), v_tb, is_key, v_us, 33_333);
            sink.write(
                vpkt,
                WriteContext {
                    meta: vmeta,
                    discontinuity: false,
                    queue_age: Duration::ZERO,
                },
                &control,
            )
            .unwrap();
            let cur_len = sink.bytes_written();
            if cur_len > prev_len {
                prev_len = cur_len;
                stall_frames = 0;
            } else {
                stall_frames += 1;
                max_stall_frames = max_stall_frames.max(stall_frames);
            }
        }
        sink.finish(&control).unwrap();

        assert!(
            max_stall_frames <= 3,
            "FLV initial video stalled for {max_stall_frames} consecutive frames (>100 ms) with ManualMs(2000)"
        );
        let (samples, dts, _) =
            decode_audio_stats(&out_flv).expect("delayed FLV must decode audio");
        assert!(
            dts.windows(2).all(|w| w[1] > w[0]),
            "delayed FLV audio DTS must stay strictly monotonic"
        );
        let (lead_peak, _) = peak_and_rms(&samples[0..91_200]); // [0.00 s, 1.90 s)
        let (tail_peak, _) = peak_and_rms(&samples[105_600..153_600]); // [2.20 s, 3.20 s)
        assert_eq!(lead_peak, 0.0, "leading 2 s delay gap must be silent AAC");
        assert!(
            tail_peak > 0.25,
            "delayed audio after 2 s must be audible: {tail_peak}"
        );
    }
}

#[test]
fn starting_live_or_local_muted_allows_runtime_unmute_through_video_encoder() {
    use std::io::Read;
    use std::net::TcpListener;

    use crate::ffmpeg::encoder::{EncoderConfig, VideoEncoder};

    crate::init();
    let dir = tempfile::tempdir().unwrap();
    let src_mp4 = dir.path().join("tone_src.mp4");
    let st = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=3",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*440*t)|0.5*sin(2*PI*440*t):s=48000:d=3",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ])
        .arg(&src_mp4)
        .status()
        .expect("ffmpeg generate tone fixture");
    assert!(st.success());

    // 1. Live-only FLV over localhost TCP starting muted (`AudioMuteControl::new(false, true)`),
    //    then unmuted at t = 1.0 s via `set_live_muted(false)`:
    //    first ~1 s must be silent and tail must become audible!
    {
        let received_flv = dir.path().join("live_start_muted.flv");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let out_clone = received_flv.clone();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let _ = stream.read_to_end(&mut buf);
            std::fs::write(&out_clone, &buf).unwrap();
        });

        let mute = AudioMuteControl::new(false, true);
        let cfg = EncoderConfig {
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            container: Container::Flv,
            low_latency: true,
            gop_size: Some(15),
            audio_source: Some(vec![src_mp4.clone()]),
            audio_mute: mute.clone(),
            ..Default::default()
        };
        let url = format!("tcp://{addr}");
        let mut enc = VideoEncoder::new(Path::new(&url), 64, 64, Rational(30, 1), &cfg).unwrap();
        let nv12 = vec![128u8; 64 * 64 * 3 / 2];
        for i in 0..75usize {
            if i == 30 {
                // Unmute live audio after 1.0 s (30 frames @ 30 fps).
                mute.set_live_muted(false);
            }
            enc.write_nv12_frame(&nv12, None).unwrap();
        }
        enc.finish().unwrap();
        server.join().unwrap();

        let (samples, dts, _) =
            decode_audio_stats(&received_flv).expect("live-unmuted FLV must decode audio");
        assert!(
            dts.windows(2).all(|w| w[1] > w[0]),
            "live FLV DTS must remain strictly monotonic across initial mute -> unmute"
        );
        let (first_sec_peak, _) = peak_and_rms(&samples[0..38_400]); // [0.00 s, 0.80 s)
        let (tail_peak, _) = peak_and_rms(&samples[67_200..105_600]); // [1.40 s, 2.20 s)
        assert_eq!(
            first_sec_peak, 0.0,
            "live stream started muted must be silent during first second"
        );
        assert!(
            tail_peak > 0.25,
            "set_live_muted(false) after 1 s must restore audible live audio: {tail_peak}"
        );
    }

    // 2. Symmetric local recording starting muted (`AudioMuteControl::new(true, false)`),
    //    then unmuted at t = 1.0 s via `set_local_muted(false)`.
    {
        let local_mp4 = dir.path().join("local_start_muted.mp4");
        let mute = AudioMuteControl::new(true, false);
        let cfg = EncoderConfig {
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            container: Container::Mp4,
            low_latency: true,
            audio_source: Some(vec![src_mp4]),
            audio_mute: mute.clone(),
            ..Default::default()
        };
        let mut enc = VideoEncoder::new(&local_mp4, 64, 64, Rational(30, 1), &cfg).unwrap();
        let nv12 = vec![128u8; 64 * 64 * 3 / 2];
        for i in 0..75usize {
            if i == 30 {
                mute.set_local_muted(false);
            }
            enc.write_nv12_frame(&nv12, None).unwrap();
        }
        enc.finish().unwrap();

        let (samples, dts, _) =
            decode_audio_stats(&local_mp4).expect("local-unmuted MP4 must decode audio");
        assert!(dts.windows(2).all(|w| w[1] > w[0]));
        let (first_sec_peak, _) = peak_and_rms(&samples[0..38_400]); // [0.00 s, 0.80 s)
        let (tail_peak, _) = peak_and_rms(&samples[67_200..105_600]); // [1.40 s, 2.20 s)
        assert_eq!(
            first_sec_peak, 0.0,
            "local recording started muted must be silent during first second"
        );
        assert!(
            tail_peak > 0.25,
            "set_local_muted(false) after 1 s must restore audible local audio: {tail_peak}"
        );
    }
}

#[test]
fn negative_audio_delay_never_stalls_live_tcp_flv_video_near_eof() {
    use std::io::Read;
    use std::net::TcpListener;

    use crate::ffmpeg::encoder::{EncoderConfig, VideoEncoder};
    use crate::output::AudioDelaySync;

    crate::init();
    let dir = tempfile::tempdir().unwrap();
    let src_mp4 = dir.path().join("tone_5s_30fps.mp4");
    let st = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=5",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*440*t)|0.5*sin(2*PI*440*t):s=48000:d=5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-bf",
            "0",
            "-g",
            "15",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ])
        .arg(&src_mp4)
        .status()
        .expect("ffmpeg generate 5s fixture");
    assert!(st.success());

    // Run ManualMs(-2000) and ManualMs(-6000) in parallel (~5 s wall clock total).
    // Without unconditional LIVE_MAX_INTERLEAVE_DELTA_US, -2000 stalls for 2.0 s at t=3.0 s
    // and -6000 withholds all 5.0 s of video until trailer finalization.
    let run_case = |delay_ms: f64, src: std::path::PathBuf| {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let mut total_bytes = 0usize;
            let mut first_media_at: Option<Instant> = None;
            let mut last_chunk_at: Option<Instant> = None;
            let mut max_gap = Duration::ZERO;
            let mut chunks = 0usize;
            loop {
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        let now = Instant::now();
                        total_bytes += n;
                        chunks += 1;
                        // Skip tiny initial FLV header burst (< 64 bytes) before timing media delivery.
                        if total_bytes > 256 {
                            if first_media_at.is_none() {
                                first_media_at = Some(now);
                            }
                            if let Some(prev) = last_chunk_at {
                                max_gap = max_gap.max(now.saturating_duration_since(prev));
                            }
                            last_chunk_at = Some(now);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => panic!("tcp read failed: {e}"),
                }
            }
            (total_bytes, chunks, max_gap)
        });

        let cfg = EncoderConfig {
            encoder_name: Some("libx264".into()),
            preset: Some("ultrafast".into()),
            container: Container::Flv,
            low_latency: true,
            gop_size: Some(15),
            audio_source: Some(vec![src]),
            audio_delay: AudioDelaySync::ManualMs(delay_ms),
            ..Default::default()
        };
        let url = format!("tcp://{addr}");
        let mut enc = VideoEncoder::new(Path::new(&url), 64, 64, Rational(30, 1), &cfg).unwrap();
        let nv12 = vec![128u8; 64 * 64 * 3 / 2];
        for _ in 0..150 {
            enc.write_nv12_frame(&nv12, None).unwrap();
        }
        enc.finish().unwrap();

        let (total_bytes, chunks, max_gap) = server.join().unwrap();
        assert!(
            total_bytes > 4_096 && chunks >= 20,
            "delay={delay_ms}ms: expected continuous live FLV stream, got {total_bytes} bytes in {chunks} chunks"
        );
        assert!(
            max_gap < Duration::from_millis(150),
            "delay={delay_ms}ms: live TCP FLV video stalled for {:?} (>= 150 ms)",
            max_gap
        );
    };

    let src1 = src_mp4.clone();
    let h1 = std::thread::spawn(move || run_case(-2000.0, src1));
    let h2 = std::thread::spawn(move || run_case(-6000.0, src_mp4));
    h1.join().unwrap();
    h2.join().unwrap();
}

#[test]
fn direct_mpegts_adts_aac_supports_start_muted_and_runtime_unmute() {
    use std::io::Read;
    use std::net::TcpListener;

    use crate::ffmpeg::encoder::{EncoderConfig, VideoEncoder};

    crate::init();
    let dir = tempfile::tempdir().unwrap();
    let src_ts = dir.path().join("direct_adts.ts");
    let st = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x64:r=30:d=3",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*440*t)|0.5*sin(2*PI*440*t):s=48000:d=3",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-bf",
            "0",
            "-g",
            "15",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-f",
            "mpegts",
        ])
        .arg(&src_ts)
        .status()
        .expect("ffmpeg generate direct mpegts fixture");
    assert!(st.success());

    // Confirm the direct `.ts` input has empty AAC extradata (raw ADTS framing) and is accepted.
    {
        let ictx = format::input(&src_ts).unwrap();
        let a_stream = ictx.streams().best(ffmpeg::media::Type::Audio).unwrap();
        let a_params = a_stream.parameters();
        // SAFETY: `a_params` owns live `AVCodecParameters`.
        let extradata_size = unsafe { (*a_params.as_ptr()).extradata_size };
        assert_eq!(
            extradata_size, 0,
            "direct MPEG-TS ADTS AAC input must have empty extradata"
        );
        assert!(
            super::can_substitute_silence(&a_params),
            "direct MPEG-TS ADTS AAC-LC must support silent packet substitution"
        );
    }

    // Feed direct `.ts` into VideoEncoder over localhost TCP FLV starting live-muted,
    // then unmute at frame 30 (1.0 s): first ~1 s must be silent and remaining 2 s audible.
    let received_flv = dir.path().join("ts_live_unmute.flv");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let out_clone = received_flv.clone();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = Vec::new();
        let _ = stream.read_to_end(&mut buf);
        std::fs::write(&out_clone, &buf).unwrap();
    });

    let mute = AudioMuteControl::new(false, true);
    let cfg = EncoderConfig {
        encoder_name: Some("libx264".into()),
        preset: Some("ultrafast".into()),
        container: Container::Flv,
        low_latency: true,
        gop_size: Some(15),
        audio_source: Some(vec![src_ts.clone()]),
        audio_mute: mute.clone(),
        ..Default::default()
    };
    let url = format!("tcp://{addr}");
    let mut enc = VideoEncoder::new(Path::new(&url), 64, 64, Rational(30, 1), &cfg).unwrap();
    let nv12 = vec![128u8; 64 * 64 * 3 / 2];
    for i in 0..90usize {
        if i == 30 {
            mute.set_live_muted(false);
        }
        enc.write_nv12_frame(&nv12, None).unwrap();
    }
    enc.finish().unwrap();
    server.join().unwrap();

    let (samples, dts, _) =
        decode_audio_stats(&received_flv).expect("direct .ts ADTS FLV must decode cleanly");
    assert!(
        dts.windows(2).all(|w| w[1] > w[0]),
        "direct .ts FLV audio DTS must stay strictly monotonic"
    );
    let (first_sec_peak, _) = peak_and_rms(&samples[0..38_400]); // [0.00 s, 0.80 s)
    let (tail_peak, _) = peak_and_rms(&samples[67_200..124_800]); // [1.40 s, 2.60 s)
    assert_eq!(
        first_sec_peak, 0.0,
        "direct .ts live stream started muted must be silent during first second"
    );
    assert!(
        tail_peak > 0.25,
        "unmuting direct .ts ADTS stream at frame 30 must restore audible audio: {tail_peak}"
    );
}

#[test]
fn owned_packet_try_share_is_zero_copy_and_header_independent() {
    use ffmpeg_next::packet::Ref as _;

    let (_, encoded) = encode_h264_packets(4, 4);
    let mut original = encoded[0].as_packet().clone();
    original.set_pts(Some(1000));
    original.set_dts(Some(1000));
    original.set_stream(0);

    let mut owned = OwnedPacket::new(original);
    let shared = owned.try_share().unwrap();
    // SAFETY: both `owned` and `shared` are live FFmpeg packets backed by `AVBufferRef`.
    let (orig_ptr, shared_ptr) = unsafe {
        (
            (*owned.as_packet().as_ptr()).data,
            (*shared.as_packet().as_ptr()).data,
        )
    };
    assert!(!orig_ptr.is_null());
    assert_eq!(
        orig_ptr, shared_ptr,
        "OwnedPacket::try_share must share AVBufferRef payload without copying"
    );

    // Rescaling timestamps and changing stream index on `owned` must not mutate `shared`.
    let _ = owned.prepare_for_mux(2, Rational(1, 1_000_000), Rational(1, 90_000), None);
    assert_eq!(shared.as_packet().stream(), 0);
    assert_eq!(shared.as_packet().pts(), Some(1000));
    assert_eq!(shared.as_packet().dts(), Some(1000));
}

#[test]
fn silent_audio_rebases_forward_on_discontinuity_without_synthesizing_gap() {
    crate::init();
    let dir = tempfile::tempdir().unwrap();
    let (params, encoded) = encode_h264_packets(4, 4);
    let flv_path = dir.path().join("discontinuity_gap.flv");
    let control = EgressControl::new(Duration::from_secs(5), None);
    let mut sink = NetworkSink::new(
        flv_path.to_string_lossy().into_owned(),
        ContainerPolicy::for_container(Container::Flv),
        OutputColor::default(),
        Rational(30, 1),
        false,
        params,
        None,
        true,
        AudioMuteControl::default(),
    );
    sink.connect(&control).unwrap();

    // Frame 0 at t = 0, then a 10-second drop-gap discontinuity to Frame 1 at t = 10s.
    let mut p0 = encoded[0].as_packet().clone();
    p0.set_pts(Some(0));
    p0.set_dts(Some(0));
    let (pkt0, meta0) = FfmpegPacket::video(
        OwnedPacket::new(p0),
        Rational(1, 1_000_000),
        true,
        0,
        33_333,
    );
    sink.write(
        pkt0,
        WriteContext {
            meta: meta0,
            discontinuity: false,
            queue_age: Duration::ZERO,
        },
        &control,
    )
    .unwrap();

    let mut p1 = encoded[0].as_packet().clone();
    p1.set_pts(Some(10_000_000));
    p1.set_dts(Some(10_000_000));
    let (pkt1, meta1) = FfmpegPacket::video(
        OwnedPacket::new(p1),
        Rational(1, 1_000_000),
        true,
        10_000_000,
        33_333,
    );
    sink.write(
        pkt1,
        WriteContext {
            meta: meta1,
            discontinuity: true,
            queue_age: Duration::ZERO,
        },
        &control,
    )
    .unwrap();
    sink.finish(&control).unwrap();

    // Without discontinuity rebasing, 10 seconds at 44.1kHz / 1024 would synthesize ~430 AAC frames.
    // With discontinuity rebasing, only a handful of silent frames covering the 2 video frames are written.
    let mut ictx = format::input(&flv_path).unwrap();
    let audio_packets = ictx
        .packets()
        .filter(|(s, _)| s.parameters().medium() == ffmpeg::media::Type::Audio)
        .count();
    assert!(
        audio_packets < 20,
        "discontinuity must rebase silent AAC forward instead of synthesizing 10s gap; got {audio_packets} audio packets"
    );
}

#[test]
fn ffmpeg_error_classifier_separates_config_fatal_and_transport() {
    use super::rtmp::classify_ffmpeg_code;
    use ffmpeg_next::sys;

    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR_PROTOCOL_NOT_FOUND, false),
        EgressError::InvalidConfig(_)
    ));
    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR_MUXER_NOT_FOUND, false),
        EgressError::InvalidConfig(_)
    ));
    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR_ENCODER_NOT_FOUND, false),
        EgressError::InvalidConfig(_)
    ));
    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR_OPTION_NOT_FOUND, false),
        EgressError::InvalidConfig(_)
    ));
    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR(sys::EINVAL), false),
        EgressError::InvalidConfig(_)
    ));
    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR_INVALIDDATA, false),
        EgressError::InvalidConfig(_)
    ));

    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR_HTTP_UNAUTHORIZED, false),
        EgressError::Fatal(_)
    ));
    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR_HTTP_FORBIDDEN, false),
        EgressError::Fatal(_)
    ));
    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR(sys::EACCES), false),
        EgressError::Fatal(_)
    ));

    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR(sys::EPIPE), false),
        EgressError::Transport(_)
    ));
    assert!(matches!(
        classify_ffmpeg_code(sys::AVERROR(sys::ETIMEDOUT), false),
        EgressError::Transport(_)
    ));
    assert_eq!(
        classify_ffmpeg_code(sys::AVERROR(sys::EPIPE), true),
        EgressError::Cancelled
    );
}

#[test]
fn audio_enqueued_while_live_muted_remains_silent_even_if_unmuted_before_drain() {
    crate::init();
    let dir = tempfile::tempdir().unwrap();
    let (v_params, v_packets) = encode_h264_packets(20, 10);
    let (a_params, a_packets) = encode_aac_tone_packets(48_000, 32);
    let a_tb = Rational(1, 48_000);
    let v_tb = Rational(1, 1_000_000);

    // Wrap `NetworkSink` in a pausable delegate so packets sit queued while we unmute.
    struct PausableNetworkSink {
        inner: NetworkSink,
        paused: Arc<(Mutex<bool>, Condvar)>,
        entered: Arc<AtomicBool>,
    }
    impl PacketSink for PausableNetworkSink {
        type Packet = FfmpegPacket;
        fn connect(&mut self, control: &EgressControl) -> Result<(), EgressError> {
            self.inner.connect(control)
        }
        fn write(
            &mut self,
            packet: Self::Packet,
            ctx: WriteContext,
            control: &EgressControl,
        ) -> Result<(), EgressError> {
            {
                let (lock, cvar) = &*self.paused;
                let mut g = lock.lock().unwrap();
                while *g {
                    self.entered.store(true, Ordering::Release);
                    g = cvar.wait(g).unwrap();
                }
            }
            self.inner.write(packet, ctx, control)
        }
        fn flush(&mut self, control: &EgressControl) -> Result<(), EgressError> {
            self.inner.flush(control)
        }
        fn finish(&mut self, control: &EgressControl) -> Result<(), EgressError> {
            self.inner.finish(control)
        }
    }

    let local_mp4 = dir.path().join("enqueue_mute_local.mp4");
    let live_flv = dir.path().join("enqueue_mute_live.flv");
    let mute = AudioMuteControl::new(false, true);
    let local = LocalMuxer::open(
        &local_mp4,
        Container::Mp4,
        v_params.as_params(),
        Rational(30, 1),
        false,
        Some((&a_params, a_tb)),
        mute.clone(),
        Default::default(),
        None,
    )
    .unwrap();
    let paused = Arc::new((Mutex::new(true), Condvar::new()));
    let entered = Arc::new(AtomicBool::new(false));
    let flv_sink = NetworkSink::new(
        live_flv.to_string_lossy().into_owned(),
        ContainerPolicy::for_container(Container::Flv),
        OutputColor::default(),
        Rational(30, 1),
        false,
        OwnedParameters::copy_from(v_params.as_params()),
        Some((OwnedParameters::copy_from(&a_params), a_tb)),
        true,
        mute.clone(),
    );
    let live = LiveEgress::spawn(
        PausableNetworkSink {
            inner: flv_sink,
            paused: Arc::clone(&paused),
            entered: Arc::clone(&entered),
        },
        EgressOptions {
            max_queue_packets: 128,
            max_queue_age: None,
            require_initial_keyframe: false,
            network_timeout: Duration::from_secs(5),
            finish_timeout: Duration::from_secs(5),
            ..Default::default()
        },
    )
    .unwrap();
    let mut tee = PacketTee::new(local, live, true, false, mute.clone());

    // Enqueue all audio & video while live is muted and worker is paused on the first packet.
    let mut a_cursor = 0usize;
    for pkt in &v_packets {
        let mut v_copy = pkt.as_packet().clone();
        let pts = v_copy.pts().unwrap_or(0);
        while a_cursor < a_packets.len() {
            let a_us = a_packets[a_cursor]
                .dts()
                .or_else(|| a_packets[a_cursor].pts())
                .unwrap_or(0)
                .rescale(a_tb, v_tb);
            if a_us > pts {
                break;
            }
            let mut a_copy = a_packets[a_cursor].clone();
            tee.write_audio(&mut a_copy, a_tb).unwrap();
            a_cursor += 1;
        }
        tee.write_video(&mut v_copy, v_tb, pts, 33_333).unwrap();
    }
    for pkt in &a_packets[a_cursor..] {
        let mut a_copy = pkt.clone();
        tee.write_audio(&mut a_copy, a_tb).unwrap();
    }

    // Wait until worker is paused, then unmute live BEFORE the queue drains.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !entered.load(Ordering::Acquire) {
        assert!(
            Instant::now() < deadline,
            "pausable sink never entered write"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    mute.set_live_muted(false);
    *paused.0.lock().unwrap() = false;
    paused.1.notify_all();
    tee.finish().unwrap();

    // Every audio packet was enqueued while muted, so live FLV must remain 100% silent.
    let (live_samples, _, _) = decode_audio_stats(&live_flv).expect("live FLV must decode");
    let (live_peak, _) = peak_and_rms(&live_samples);
    assert_eq!(
        live_peak, 0.0,
        "packets queued while live-muted leaked audio after later unmute: peak={live_peak}"
    );
}
