//! SRT-Rauchtest: kodiert synthetische Frames und sendet sie per SRT.
//!
//! Empfänger zuerst starten (siehe README), dann:
//!   cargo run --release -p reco-io --example srt_smoke -- [srt-url] [sekunden]
use std::path::Path;

use ffmpeg_next::Rational;
use reco_io::ffmpeg::encoder::{Container, EncoderConfig, VideoEncoder};

/// Minimaler stderr-Logger, damit Reconnect-Meldungen sichtbar sind (ohne Extra-Dependency).
struct StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Info
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) && r.target().starts_with("reco_io") {
            eprintln!("[{}] {}", r.level(), r.args());
        }
    }
    fn flush(&self) {}
}

fn main() {
    log::set_logger(&StderrLogger)
        .map(|()| log::set_max_level(log::LevelFilter::Info))
        .ok();
    let mut args = std::env::args().skip(1);
    let url = args
        .next()
        .unwrap_or_else(|| "srt://127.0.0.1:8890?latency=2000".to_string());
    let secs: u32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(15);

    let (w, h, fps) = (1280u32, 720u32, 30u32);
    let config = EncoderConfig {
        container: Container::Matroska,
        gop_size: Some(fps),
        stream_url: Some(url.clone()),
        ..Default::default()
    };
    let out = std::env::temp_dir().join("srt_smoke_local.mkv");
    let mut enc = VideoEncoder::new(Path::new(&out), w, h, Rational(fps as i32, 1), &config)
        .expect("Encoder konnte nicht erstellt werden");

    eprintln!("Sende {secs}s an {url} (lokale Kopie: {})", out.display());
    let mut frame = vec![0u8; (w * h * 4) as usize];
    let start = std::time::Instant::now();
    for n in 0..secs * fps {
        // Wandernder Balken + Farbverlauf, damit man Ruckler/Aussetzer sieht.
        let bar = (n * 16) % w;
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let on = x >= bar && x < bar + 24;
                frame[i] = if on { 255 } else { (x * 255 / w) as u8 };
                frame[i + 1] = if on { 255 } else { (y * 255 / h) as u8 };
                frame[i + 2] = if on { 255 } else { (n % 256) as u8 };
                frame[i + 3] = 255;
            }
        }
        enc.write_frame(&frame).expect("write_frame");
        // Echtzeit-Pacing wie eine Live-Kamera
        let due = std::time::Duration::from_secs_f64((n + 1) as f64 / fps as f64);
        if let Some(wait) = due.checked_sub(start.elapsed()) {
            std::thread::sleep(wait);
        }
    }
    enc.finish().expect("finish");
    eprintln!("Fertig nach {:.1}s", start.elapsed().as_secs_f32());
}
