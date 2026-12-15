//! Real loopback RTSP/TCP decode and source lifecycle checks.

mod audio;
#[cfg(all(feature = "gpu", target_os = "linux"))]
mod native;
mod peer;
mod pipeline;

use super::*;
use crate::decoder_cleanup::DecoderTask;
use crate::frame_sync::Config;
use peer::Peer;

fn config() -> RtspConfig {
    RtspConfig {
        fps: (10, 1),
        synchronization: Config {
            wait_us: 150_000,
            skew_us: 30_000,
            max_age_us: 350_000,
            capacity: 4,
        },
        open_timeout: Duration::from_secs(3),
        read_timeout: Duration::from_millis(500),
        software_decode: true,
    }
}

fn input(peer: &Peer) -> RtspInput {
    RtspInput::new(peer.url.clone(), 0)
}

#[test]
fn validates_inputs_redacts_credentials_and_rejects_unexplained_clock_offset() {
    let mut bad_fps = config();
    bad_fps.fps = (0, 1);
    let err = RtspSource::open(
        vec![RtspInput::new(
            "rtsp://private:secret@127.0.0.1:1/stream",
            0,
        )],
        bad_fps,
        Arc::default(),
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("cadence") && !err.to_string().contains("secret"));

    for url in [
        "file:///tmp/v",
        "https://example.invalid",
        "rtsp://",
        "rtsp://127.0.0.1/\0",
    ] {
        assert!(RtspSource::open(vec![RtspInput::new(url, 0)], config(), Arc::default()).is_err());
    }

    let peers = [Peer::mapped(30, 0, None), Peer::mapped(30, 7_000_000, None)];
    let mut src =
        RtspSource::open(peers.iter().map(input).collect(), config(), Arc::default()).unwrap();
    assert!(src.next_frame().is_err());
}

#[test]
fn open_deadlines_cancellation_and_second_input_failure_stop_workers() {
    for cancel in [false, true] {
        let peer = Peer::silent();
        let stop = Arc::new(AtomicBool::new(false));
        let token = stop.clone();
        let canceller = cancel.then(|| {
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(60));
                token.store(true, Ordering::Relaxed);
            })
        });
        let mut opts = config();
        opts.open_timeout = Duration::from_millis(200);
        let t0 = Instant::now();
        assert!(RtspSource::open(vec![input(&peer)], opts, stop).is_err());
        assert!(t0.elapsed() < Duration::from_secs(2));
        if let Some(t) = canceller {
            t.join().unwrap();
        }
    }

    let peers = [Peer::video(30, None), Peer::silent()];
    let mut opts = config();
    opts.open_timeout = Duration::from_millis(350);
    let t0 = Instant::now();
    assert!(RtspSource::open(peers.iter().map(input).collect(), opts, Arc::default()).is_err());
    assert!(t0.elapsed() < Duration::from_secs(2));
}

#[test]
fn rtsp_decode_cadence_cancellation_and_active_socket_interrupt() {
    let peer = Peer::video(30, None);
    let stop = Arc::new(AtomicBool::new(false));
    let mut src = RtspSource::open(vec![input(&peer)], config(), stop.clone()).unwrap();
    assert_eq!(src.info().stream_sizes(), [(64, 32)]);
    assert_eq!(src.info().fps_rational, Some((10, 1)));
    assert!(!src.is_gpu_resident());
    let mut last = None;
    for _ in 0..8 {
        let f = src.next_frame().unwrap().unwrap();
        let pts = f.pts_us.unwrap();
        assert!(last.is_none_or(|l| pts > l));
        let cap = f.capture.unwrap();
        assert!(cap.at_us >= cap.times_us[0] && cap.at_us - cap.times_us[0] <= 350_000);
        let FrameSet::Yuv420p(imgs) = f.images else {
            panic!("host images")
        };
        assert_eq!(imgs[0].y.len(), 64 * 32);
        assert!(imgs[0].y.iter().any(|&p| p > 32));
        last = Some(pts);
    }
    stop.store(true, Ordering::Relaxed);
    assert!(src.next_frame().unwrap().is_none() && src.is_exhausted());
    let t0 = Instant::now();
    drop(src);
    assert!(t0.elapsed() < Duration::from_secs(2));

    // Active socket read responds promptly to cancellation even with long read_timeout.
    let peer = Peer::video(30, None);
    let stop = Arc::new(AtomicBool::new(false));
    let mut opts = config();
    opts.read_timeout = Duration::from_secs(10);
    let src = RtspSource::open(vec![input(&peer)], opts, stop.clone()).unwrap();
    std::thread::sleep(Duration::from_millis(3100));
    let t0 = Instant::now();
    stop.store(true, Ordering::Relaxed);
    drop(src);
    assert!(t0.elapsed() < Duration::from_secs(2));
}

#[test]
fn interactive_polling_pause_backlog_skip_and_deferred_cleanup() {
    // Non-blocking try_next_frame polling + cancel.
    let peer = Peer::video(40, None);
    let stop = Arc::new(AtomicBool::new(false));
    let mut src = RtspSource::open(vec![input(&peer)], config(), stop.clone()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(4);
    let (mut frames, mut pending) = (Vec::new(), 0);
    while frames.len() < 8 {
        assert!(Instant::now() < deadline);
        let before = Instant::now();
        let frame = src.try_next_frame().unwrap();
        assert!(before.elapsed() < Duration::from_millis(100));
        if let Some(f) = frame {
            frames.push(f.pts_us.unwrap());
        } else {
            pending += 1;
            assert!(!src.is_exhausted());
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    assert!(pending > 20 && frames.windows(2).all(|p| p[1] > p[0]));
    assert!(src.next_frame().unwrap().unwrap().pts_us.unwrap() > *frames.last().unwrap());
    stop.store(true, Ordering::Relaxed);
    assert!(src.try_next_frame().unwrap().is_none() && src.is_exhausted());

    // Pause skips backlog and releases previous Arc owner.
    let peer = Peer::video(50, None);
    let mut src = RtspSource::open(vec![input(&peer)], config(), Arc::default()).unwrap();
    let first = src.next_frame().unwrap().unwrap();
    let first_pts = first.pts_us.unwrap();
    let FrameSet::Yuv420p(imgs) = first.images else {
        panic!("host")
    };
    let weak = Arc::downgrade(&imgs[0]);
    drop(imgs);
    while src.try_next_frame().unwrap().is_some() {}
    std::thread::sleep(Duration::from_millis(850));
    assert!(
        src.workers.shared().lock().cameras[0].queue.len() <= config().synchronization.capacity
    );
    let resumed = src.next_frame().unwrap().unwrap();
    assert!(resumed.pts_us.unwrap() - first_pts >= 800_000);
    assert!(src.now_us().unwrap() - resumed.capture.unwrap().at_us < 200_000);
    assert!(weak.upgrade().is_none());

    // Deferred cleanup stops workers immediately and defers join to scope drop.
    let peer = Peer::video(30, None);
    let mut src = RtspSource::open(vec![input(&peer)], config(), Arc::default()).unwrap();
    let shared = src.workers.shared().clone();
    let (release, wait) = std::sync::mpsc::channel();
    src.workers
        .push_test_task(DecoderTask::new(std::thread::spawn(move || {
            wait.recv_timeout(Duration::from_secs(3)).unwrap();
        })));
    let cleanup = crate::DecoderCleanup::default();
    src.defer_cleanup(&cleanup);
    drop(src);
    assert!(shared.is_stopped());
    let (joined, done) = std::sync::mpsc::channel();
    let owner = std::thread::spawn(move || {
        drop(cleanup);
        joined.send(()).unwrap();
    });
    assert!(done.recv_timeout(Duration::from_millis(30)).is_err());
    release.send(()).unwrap();
    done.recv_timeout(Duration::from_secs(2)).unwrap();
    owner.join().unwrap();
}

#[test]
fn stall_disconnect_and_clock_reset_fail_stickily() {
    // Connected stall errors stickily in both blocking and polling reads.
    let peer = Peer::video(5, None);
    let mut src = RtspSource::open(vec![input(&peer)], config(), Arc::default()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    let err = loop {
        assert!(Instant::now() < deadline);
        match src.try_next_frame() {
            Ok(_) => assert!(!src.is_exhausted()),
            Err(e) => break e.to_string(),
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(src.next_frame().err().unwrap().to_string(), err);
    assert_eq!(src.try_next_frame().err().unwrap().to_string(), err);

    // Disconnected live camera is an error, never EOF.
    let peer = Peer::video(30, None);
    let mut src = RtspSource::open(vec![input(&peer)], config(), Arc::default()).unwrap();
    assert!(src.next_frame().unwrap().is_some());
    drop(peer);
    let t0 = Instant::now();
    loop {
        match src.next_frame() {
            Err(_) => break,
            Ok(None) => panic!("disconnect must not look like EOF"),
            Ok(Some(_)) => assert!(t0.elapsed() < Duration::from_secs(2)),
        }
    }

    // Clock reset survives queue eviction.
    let peer = Peer::video(30, Some(7));
    let mut src = RtspSource::open(vec![input(&peer)], config(), Arc::default()).unwrap();
    std::thread::sleep(Duration::from_millis(1000));
    assert!(
        src.workers.shared().lock().cameras[0].queue.len() <= config().synchronization.capacity
    );
    assert!(
        src.next_frame()
            .err()
            .unwrap()
            .to_string()
            .contains("clock reset")
    );
}

#[test]
fn mapped_cameras_preserve_missing_capture_and_age_bounds() {
    let peers = [
        Peer::mapped(40, 0, None),
        Peer::mapped(40, 7_000_000, Some(12)),
    ];
    let mut src = RtspSource::open(
        vec![
            input(&peers[0]),
            RtspInput {
                timestamp_offset_us: -7_000_000,
                ..input(&peers[1])
            },
        ],
        config(),
        Arc::default(),
    )
    .unwrap();
    let mut selected = Vec::new();
    for _ in 0..20 {
        let times = src.next_frame().unwrap().unwrap().capture.unwrap();
        assert_eq!(times.times_us.len(), 2);
        for &t in &times.times_us {
            assert!(times.at_us - t <= 350_000 && (t + src.media_origin_us) % 100_000 == 0);
        }
        assert_ne!(times.times_us[1] + src.media_origin_us, 1_200_000);
        selected.push(times.times_us);
    }
    assert!(selected.first().unwrap()[1] + src.media_origin_us < 1_200_000);
    assert!(selected.last().unwrap()[1] + src.media_origin_us > 1_200_000);
    assert!(
        selected
            .windows(2)
            .all(|p| (0..2).all(|i| p[1][i] >= p[0][i]))
    );
}

#[test]
fn rtsp_open_summary_formats_sizes_fps_and_delivery_mode() {
    assert_eq!(
        format_rtsp_open_summary(&[(1920, 1080), (1920, 1080)], (30, 1), "CUDA zero-copy"),
        "RtspSource opened: 2 stream(s) [1920x1080, 1920x1080] @ 30 fps, delivery=CUDA zero-copy"
    );
    assert_eq!(
        format_rtsp_open_summary(
            &[(3840, 2160)],
            (30000, 1001),
            "host fallback (software decode requested)",
        ),
        "RtspSource opened: 1 stream(s) [3840x2160] @ 29.97 fps, delivery=host fallback (software decode requested)"
    );
}
