//! Bounded encoded audio from the same demux connection and media clock as live video.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use ffmpeg_next::{self as ffmpeg, codec};

const DEFAULT_MAX_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_MAX_PACKETS: usize = 4096;
/// Safety headroom added on top of pipeline lookahead delay for demux/network bursts.
const DELAY_HEADROOM_SECS: f64 = 4.0;
/// Worst-case packet rate budgeted per second of lookahead (covers 4 ms RTP/PCM framing).
const BUDGET_PACKETS_PER_SEC: f64 = 250.0;
/// Worst-case audio bitrate budgeted per second of lookahead (~512 KiB/s).
const BUDGET_BYTES_PER_SEC: f64 = 512.0 * 1024.0;
/// Hard ceiling so extreme lookahead values cannot allocate unbounded RAM.
const HARD_MAX_BYTES: usize = 64 * 1024 * 1024;
const HARD_MAX_PACKETS: usize = 65_536;
pub(crate) const TIME_BASE: ffmpeg::Rational = ffmpeg::Rational(1, 1_000_000);

struct Queue {
    packets: VecDeque<ffmpeg::Packet>,
    bytes: usize,
    max_bytes: usize,
    max_packets: usize,
    origin_us: Option<i64>,
    previous_us: Option<i64>,
    delay_us: i64,
    discard: bool,
}

impl Default for Queue {
    fn default() -> Self {
        Self {
            packets: VecDeque::new(),
            bytes: 0,
            max_bytes: DEFAULT_MAX_BYTES,
            max_packets: DEFAULT_MAX_PACKETS,
            origin_us: None,
            previous_us: None,
            delay_us: 0,
            discard: false,
        }
    }
}

impl Queue {
    fn is_before_output_start(&self, dts_us: i64) -> bool {
        let Some(origin) = self.origin_us else {
            return false;
        };
        let dts = i128::from(dts_us);
        let origin = i128::from(origin);
        dts < origin || dts - origin + i128::from(self.delay_us) < 0
    }

    fn trim_before_output_start(&mut self) {
        while self
            .packets
            .front()
            .is_some_and(|packet| self.is_before_output_start(packet.dts().unwrap()))
        {
            let old = self.packets.pop_front().unwrap();
            self.bytes -= old.size();
        }
    }
}

/// Private bridge between the live demux worker, source clock and encoded output.
#[derive(Clone)]
pub(crate) struct LiveAudio {
    pub(crate) parameters: codec::Parameters,
    pub(crate) stream_index: usize,
    input_time_base: ffmpeg::Rational,
    offset_us: i64,
    queue: Arc<Mutex<Queue>>,
}

impl LiveAudio {
    pub(crate) fn from_input(
        input: &ffmpeg::format::context::Input,
        offset_us: i64,
    ) -> Option<Self> {
        let stream = input.streams().best(ffmpeg::media::Type::Audio)?;
        Some(Self {
            parameters: stream.parameters().clone(),
            stream_index: stream.index(),
            input_time_base: stream.time_base(),
            offset_us,
            queue: Arc::new(Mutex::new(Queue::default())),
        })
    }

    /// Raise bounded queue headroom to accommodate fixed pipeline lookahead and audio delay.
    pub(crate) fn configure_for_delay_ms(&self, delay_ms: f64) {
        if !delay_ms.is_finite() || delay_ms <= 0.0 {
            return;
        }
        let secs = delay_ms / 1000.0 + DELAY_HEADROOM_SECS;
        let needed_packets = (secs * BUDGET_PACKETS_PER_SEC).ceil();
        let needed_bytes = (secs * BUDGET_BYTES_PER_SEC).ceil();
        let target_packets = (needed_packets as usize).clamp(DEFAULT_MAX_PACKETS, HARD_MAX_PACKETS);
        let target_bytes = (needed_bytes as usize).clamp(DEFAULT_MAX_BYTES, HARD_MAX_BYTES);
        let mut queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
        queue.max_packets = queue.max_packets.max(target_packets);
        queue.max_bytes = queue.max_bytes.max(target_bytes);
    }

    /// Set an explicit audio delay offset in milliseconds (positive delays audio, negative advances).
    pub(crate) fn set_delay_ms(&self, delay_ms: f64) -> Result<(), String> {
        if !delay_ms.is_finite() {
            return Err(format!("live audio delay must be finite, got {delay_ms}"));
        }
        let scaled = (delay_ms * 1000.0).round();
        if !scaled.is_finite() || scaled <= i64::MIN as f64 || scaled >= i64::MAX as f64 {
            return Err("live audio delay exceeds representable microsecond range".into());
        }
        let mut queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
        queue.delay_us = scaled as i64;
        queue.trim_before_output_start();
        Ok(())
    }

    /// Current audio delay offset in microseconds.
    pub(crate) fn delay_us(&self) -> i64 {
        let queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
        queue.delay_us
    }

    /// Silently discard all buffered and future packets (used when every destination is statically muted).
    pub(crate) fn discard(&self) {
        let mut queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
        queue.discard = true;
        queue.packets.clear();
        queue.bytes = 0;
    }

    pub(crate) fn push(&self, mut packet: ffmpeg::Packet) -> Result<(), String> {
        {
            let queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
            if queue.discard {
                return Ok(());
            }
        }

        packet.rescale_ts(self.input_time_base, TIME_BASE);
        let time = packet
            .dts()
            .or_else(|| packet.pts())
            .ok_or("live audio packet has no timestamp")?;
        let time = time
            .checked_add(self.offset_us)
            .ok_or("live audio timestamp overflow")?;
        let pts = match packet.pts() {
            Some(pts) => pts
                .checked_add(self.offset_us)
                .ok_or("live audio timestamp overflow")?,
            None => time,
        };
        packet.set_pts(Some(pts));
        packet.set_dts(Some(time));
        let mut queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
        if queue.discard {
            return Ok(());
        }
        if let Some(previous) = queue.previous_us
            && time <= previous
        {
            return Err(format!(
                "live audio clock reset or stopped: {previous} -> {time} us"
            ));
        }
        queue.previous_us = Some(time);
        if queue.is_before_output_start(time) {
            return Ok(());
        }
        if packet.size() > queue.max_bytes {
            return Err("live audio packet exceeds the bounded buffer".into());
        }
        while queue.bytes + packet.size() > queue.max_bytes
            || queue.packets.len() >= queue.max_packets
        {
            if queue.origin_us.is_some() {
                return Err("live audio output fell behind its bounded buffer".into());
            }
            let old = queue
                .packets
                .pop_front()
                .expect("nonempty full audio queue");
            queue.bytes -= old.size();
        }
        queue.bytes += packet.size();
        queue.packets.push_back(packet);
        Ok(())
    }

    pub(crate) fn set_origin(&self, origin_us: i64) {
        let mut queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
        if queue.origin_us.is_none() {
            queue.origin_us = Some(origin_us);
            queue.trim_before_output_start();
        }
    }

    /// Pop one packet on the output timeline, never waiting on a decoder worker.
    pub(crate) fn next_until(&self, time_us: i64) -> Result<Option<ffmpeg::Packet>, String> {
        let mut queue = self.queue.lock().unwrap_or_else(|error| error.into_inner());
        let Some(origin) = queue.origin_us else {
            return Ok(None);
        };
        let delay = i128::from(queue.delay_us);
        loop {
            let Some(first) = queue.packets.front() else {
                return Ok(None);
            };
            let out_dts = i128::from(first.dts().unwrap()) - i128::from(origin) + delay;
            if out_dts < 0 {
                let old = queue.packets.pop_front().unwrap();
                queue.bytes -= old.size();
                continue;
            }
            if out_dts > i128::from(time_us) {
                return Ok(None);
            }
            let out_pts = i128::from(first.pts().unwrap()) - i128::from(origin) + delay;
            let pts = i64::try_from(out_pts).map_err(|_| "live audio timestamp overflow")?;
            let dts = i64::try_from(out_dts).map_err(|_| "live audio timestamp overflow")?;
            let mut packet = queue.packets.pop_front().unwrap();
            queue.bytes -= packet.size();
            packet.set_pts(Some(pts));
            packet.set_dts(Some(dts));
            return Ok(Some(packet));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn capture(offset_us: i64) -> LiveAudio {
        LiveAudio {
            parameters: codec::Parameters::new(),
            stream_index: 1,
            input_time_base: TIME_BASE,
            offset_us,
            queue: Arc::new(Mutex::new(Queue::default())),
        }
    }

    fn packet(time: i64, size: usize) -> ffmpeg::Packet {
        let mut packet = ffmpeg::Packet::new(size);
        packet.set_pts(Some(time));
        packet.set_dts(Some(time));
        packet.set_duration(20_000);
        packet
    }

    #[test]
    fn audio_uses_video_origin_and_preserves_phase_gaps_and_duration() {
        let audio = capture(-7_000_000);
        for time in [7_100_000, 7_125_000, 7_145_000, 7_205_000] {
            audio.push(packet(time, 8)).unwrap();
        }
        assert!(audio.next_until(i64::MAX).unwrap().is_none());
        audio.set_origin(110_000);
        audio.set_origin(500_000); // Only the first selected slot anchors output.
        assert!(audio.next_until(14_999).unwrap().is_none());
        for time in [15_000, 35_000, 95_000] {
            let packet = audio.next_until(time).unwrap().unwrap();
            assert_eq!(packet.pts(), Some(time));
            assert_eq!(packet.dts(), Some(time));
            assert_eq!(packet.duration(), 20_000);
        }
        assert!(audio.next_until(i64::MAX).unwrap().is_none());
        assert_eq!(audio.queue.lock().unwrap().bytes, 0);
    }

    #[test]
    fn startup_is_rolling_but_active_overflow_is_an_error() {
        for packet_size in [1, DEFAULT_MAX_BYTES / 2] {
            let audio = capture(0);
            let count = DEFAULT_MAX_PACKETS.min(DEFAULT_MAX_BYTES / packet_size);
            for index in 0..count + 2 {
                audio.push(packet(index as i64, packet_size)).unwrap();
            }
            let queue = audio.queue.lock().unwrap();
            assert_eq!(queue.packets.len(), count);
            assert_eq!(queue.bytes, count * packet_size);
            assert_eq!(queue.packets.front().unwrap().dts(), Some(2));
            drop(queue);
            audio.set_origin(2);
            assert!(
                audio
                    .push(packet(count as i64 + 2, packet_size))
                    .unwrap_err()
                    .contains("fell behind")
            );
        }
    }

    #[test]
    fn reset_missing_timestamp_and_oversized_packet_are_rejected() {
        let audio = capture(0);
        assert!(
            audio
                .push(ffmpeg::Packet::new(1))
                .unwrap_err()
                .contains("no timestamp")
        );
        audio.push(packet(20, 1)).unwrap();
        audio.set_origin(30);
        assert!(
            audio
                .push(packet(10, 1))
                .unwrap_err()
                .contains("clock reset")
        );
        assert!(
            audio
                .push(packet(40, DEFAULT_MAX_BYTES + 1))
                .unwrap_err()
                .contains("exceeds")
        );
    }

    #[test]
    fn source_and_output_clock_overflows_are_errors() {
        assert!(
            capture(i64::MAX)
                .push(packet(10, 1))
                .unwrap_err()
                .contains("overflow")
        );
        let audio = capture(0);
        audio.set_origin(i64::MIN + 1);
        audio.push(packet(10, 1)).unwrap();
        // A far-future packet is not eligible, so no overflowing subtraction occurs.
        assert!(audio.next_until(i64::MAX).unwrap().is_none());
        let mut unusual = packet(11, 1);
        unusual.set_pts(Some(i64::MAX));
        let other = capture(0);
        other.set_origin(-1);
        other.push(unusual).unwrap();
        assert!(matches!(other.next_until(20), Err(error) if error.contains("overflow")));
    }

    #[test]
    fn lookahead_delay_scales_buffer_beyond_default_4096_packets() {
        let audio = capture(0);
        audio.configure_for_delay_ms(20_000.0);
        audio.set_origin(0);
        // 5000 packets (exceeding DEFAULT_MAX_PACKETS=4096) must buffer cleanly during active lookahead.
        for i in 0..5_000i64 {
            audio.push(packet(i * 4_000, 1024)).unwrap();
        }
        let first = audio.next_until(0).unwrap().unwrap();
        assert_eq!(first.dts(), Some(0));
        assert_eq!(audio.queue.lock().unwrap().packets.len(), 4_999);
    }

    #[test]
    fn manual_delay_shifts_live_audio_and_clips_pre_zero_packets() {
        // Positive delay (+250ms): packets at origin+0 and origin+100ms shift to 250ms and 350ms.
        let delayed = capture(0);
        delayed.set_delay_ms(250.0).unwrap();
        delayed.set_origin(1_000_000);
        for t in [900_000, 1_000_000, 1_100_000] {
            delayed.push(packet(t, 8)).unwrap();
        }
        assert!(delayed.next_until(249_999).unwrap().is_none());
        let p0 = delayed.next_until(250_000).unwrap().unwrap();
        assert_eq!((p0.pts(), p0.dts()), (Some(250_000), Some(250_000)));
        let p1 = delayed.next_until(400_000).unwrap().unwrap();
        assert_eq!((p1.pts(), p1.dts()), (Some(350_000), Some(350_000)));
        assert!(delayed.next_until(i64::MAX).unwrap().is_none());

        // Negative delay (-200ms): packets before origin+200ms clip cleanly; origin+250ms -> 50ms.
        let advanced = capture(0);
        advanced.set_delay_ms(-200.0).unwrap();
        for t in [1_000_000, 1_150_000, 1_200_000, 1_250_000] {
            advanced.push(packet(t, 8)).unwrap();
        }
        advanced.set_origin(1_000_000);
        let a0 = advanced.next_until(100_000).unwrap().unwrap();
        assert_eq!((a0.pts(), a0.dts()), (Some(0), Some(0)));
        let a1 = advanced.next_until(100_000).unwrap().unwrap();
        assert_eq!((a1.pts(), a1.dts()), (Some(50_000), Some(50_000)));
        assert!(advanced.next_until(i64::MAX).unwrap().is_none());

        // Discard drains and ignores further packets without overflowing.
        let muted = capture(0);
        muted.set_origin(0);
        muted.discard();
        for i in 0..DEFAULT_MAX_PACKETS + 100 {
            muted.push(packet(i as i64 * 20_000, 64)).unwrap();
        }
        assert!(muted.next_until(i64::MAX).unwrap().is_none());
    }
}
