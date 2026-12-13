//! Shared integration-test fixtures for `reco-io` (`ffmpeg` feature).

#![allow(dead_code)]

#[cfg(feature = "ffmpeg")]
pub mod fixtures {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener};
    use std::path::{Path, PathBuf};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread::JoinHandle;

    use ffmpeg_next as ffmpeg;
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::projection::{CameraRig, Cylinder};
    use reco_core::sink::{OutputFrame, OutputSink, PixelFormat};
    use reco_io::adapters::FfmpegFileEncoder;
    use reco_io::ffmpeg::encoder::EncoderConfig;
    use reco_io::output::Container;

    pub fn expected_luma(index: usize) -> u8 {
        24 + (index as u8).wrapping_mul(10)
    }

    pub fn center_luma(y: &[u8], width: u32, height: u32) -> u8 {
        y[(height / 2 * width + width / 2) as usize]
    }

    pub fn mean(bytes: &[u8]) -> f64 {
        bytes.iter().map(|&b| f64::from(b)).sum::<f64>() / bytes.len() as f64
    }

    pub fn stereo_calibration(w: u32, h: u32) -> Calibration {
        let lens = Lens::fisheye(
            w,
            h,
            w as f64 / 2.0,
            w as f64 / 2.0,
            w as f64 / 2.0,
            h as f64 / 2.0,
            [0.0; 4],
        );
        Calibration::new(
            vec![lens.clone(), lens],
            CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        )
    }

    pub fn mono_calibration(w: u32, h: u32) -> Calibration {
        Calibration::new(
            vec![Lens::flat(w, h)],
            Cylinder::symmetric_deg(180.0, 120.0),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        )
    }

    /// Write a numbered clip via [`FfmpegFileEncoder`]. When `noisy` is true, fills
    /// pixels with deterministic high-entropy noise plus a 32x32 center patch carrying
    /// `expected_luma(offset + i)` so frames exceed FFmpeg's 32 KiB AVIO read buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn write_numbered_clip(
        path: &Path,
        encoder_name: &str,
        container: Container,
        width: u32,
        height: u32,
        frames: usize,
        gop: u32,
        offset: usize,
        noisy: bool,
        pts_list: Option<&[Option<i64>]>,
    ) {
        let config = EncoderConfig {
            encoder_name: Some(encoder_name.into()),
            container,
            gop_size: Some(gop),
            ..Default::default()
        };
        let mut encoder = FfmpegFileEncoder::new(path, width, height, (30, 1), &config).unwrap();
        let y_len = (width * height) as usize;
        let mut pixels = vec![128u8; y_len * 3 / 2];
        for i in 0..frames {
            let base = expected_luma(offset + i);
            if noisy {
                let mut rng = ((offset + i) as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                for b in &mut pixels[..y_len] {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *b = ((rng >> 56) as u8).clamp(16, 235);
                }
                let (cx, cy) = (width as usize / 2, height as usize / 2);
                for row in cy.saturating_sub(16)..(cy + 16).min(height as usize) {
                    let s = row * width as usize + cx.saturating_sub(16);
                    let e = (s + 32).min((row + 1) * width as usize);
                    pixels[s..e].fill(base);
                }
            } else {
                pixels[..y_len].fill(base);
            }
            let pts_us = pts_list.and_then(|p| p.get(i).copied()).flatten();
            encoder
                .consume(OutputFrame {
                    data: &pixels,
                    width,
                    height,
                    format: PixelFormat::Nv12,
                    pts_us,
                })
                .unwrap();
        }
        encoder.finish().unwrap();
    }

    /// Write a custom encoded video fixture with configurable codec, rate, color range,
    /// B-frames, extra encoder options, and per-frame timestamp / luma closures.
    #[allow(clippy::too_many_arguments)]
    pub fn write_video_fixture(
        path: &Path,
        codec_name: &str,
        (width, height): (u32, u32),
        rate: (i32, i32),
        frames: usize,
        gop: u32,
        max_b_frames: usize,
        color_range: ffmpeg::color::Range,
        extra_opts: &[(&str, &str)],
        luma: impl Fn(usize) -> u8,
        pts_for: impl Fn(usize) -> i64,
    ) {
        reco_io::init();
        let codec = ffmpeg::encoder::find_by_name(codec_name).expect("test encoder");
        let mut output = ffmpeg::format::output(path).unwrap();
        let mut stream = output.add_stream(codec).unwrap();
        let mut encoder = ffmpeg::codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()
            .unwrap();
        encoder.set_width(width);
        encoder.set_height(height);
        encoder.set_format(ffmpeg::format::Pixel::YUV420P);
        encoder.set_time_base((rate.1, rate.0));
        encoder.set_frame_rate(Some(rate));
        encoder.set_gop(gop);
        encoder.set_max_b_frames(max_b_frames);
        encoder.set_color_range(color_range);
        encoder.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
        stream.set_parameters(&encoder);
        let mut options = ffmpeg::Dictionary::new();
        for &(k, v) in extra_opts {
            options.set(k, v);
        }
        let mut encoder = encoder.open_with(options).unwrap();
        stream.set_parameters(&encoder);
        output.write_header().unwrap();
        let time_base = output.stream(0).unwrap().time_base();

        let drain = |enc: &mut ffmpeg::encoder::video::Encoder,
                     out: &mut ffmpeg::format::context::Output| {
            loop {
                let mut pkt = ffmpeg::Packet::empty();
                match enc.receive_packet(&mut pkt) {
                    Ok(()) => {
                        pkt.set_stream(0);
                        pkt.set_duration(1);
                        pkt.rescale_ts((rate.1, rate.0), time_base);
                        pkt.write_interleaved(out).unwrap();
                    }
                    Err(ffmpeg::Error::Eof) => break,
                    Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
                    Err(e) => panic!("encode: {e}"),
                }
            }
        };
        for i in 0..frames {
            let mut frame =
                ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, width, height);
            frame.data_mut(0).fill(luma(i));
            frame.data_mut(1).fill(96);
            frame.data_mut(2).fill(160);
            frame.set_color_range(color_range);
            frame.set_pts(Some(pts_for(i)));
            encoder.send_frame(&frame).unwrap();
            drain(&mut encoder, &mut output);
        }
        encoder.send_eof().unwrap();
        drain(&mut encoder, &mut output);
        output.write_trailer().unwrap();
    }

    /// Mux an in-process MKV containing a 64x64@30fps video stream and a PCM S16LE audio
    /// stream with configurable start PTS, sample rate, stereo/mono, and optional dropped
    /// audio range `[gap_start_ms, gap_end_ms)`.
    #[allow(clippy::too_many_arguments)]
    pub fn write_av_mkv(
        path: &Path,
        duration_secs: usize,
        video_start_ms: i64,
        audio_start_ms: i64,
        src_rate: u32,
        stereo: bool,
        drop_range_ms: Option<(usize, usize)>,
    ) {
        reco_io::init();
        let mut octx = ffmpeg::format::output(path).unwrap();
        let global_header = octx
            .format()
            .flags()
            .contains(ffmpeg::format::Flags::GLOBAL_HEADER);

        let v_codec = ffmpeg::encoder::find_by_name("libx264")
            .or_else(|| ffmpeg::encoder::find(ffmpeg::codec::Id::H264))
            .expect("H264 encoder");
        let mut v_stream = octx.add_stream(v_codec).unwrap();
        v_stream.set_time_base((1, 1000));
        let mut v_enc = ffmpeg::codec::context::Context::new_with_codec(v_codec)
            .encoder()
            .video()
            .unwrap();
        v_enc.set_width(64);
        v_enc.set_height(64);
        v_enc.set_format(ffmpeg::format::Pixel::YUV420P);
        v_enc.set_time_base((1, 30));
        v_enc.set_frame_rate(Some((30, 1)));
        if global_header {
            v_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
        }
        let mut v_enc = v_enc.open_as(v_codec).unwrap();
        v_stream.set_parameters(&v_enc);
        let v_idx = v_stream.index();

        let layout = if stereo {
            ffmpeg::ChannelLayout::STEREO
        } else {
            ffmpeg::ChannelLayout::MONO
        };
        let channels = if stereo { 2usize } else { 1usize };
        let a_codec = ffmpeg::encoder::find(ffmpeg::codec::Id::PCM_S16LE).expect("PCM_S16LE");
        let mut a_stream = octx.add_stream(a_codec).unwrap();
        a_stream.set_time_base((1, src_rate as i32));
        let mut a_enc = ffmpeg::codec::context::Context::new_with_codec(a_codec)
            .encoder()
            .audio()
            .unwrap();
        a_enc.set_rate(src_rate as i32);
        a_enc.set_channel_layout(layout);
        a_enc.set_format(ffmpeg::format::Sample::I16(
            ffmpeg::format::sample::Type::Packed,
        ));
        a_enc.set_time_base((1, src_rate as i32));
        if global_header {
            a_enc.set_flags(ffmpeg::codec::Flags::GLOBAL_HEADER);
        }
        let mut a_enc = a_enc.open_as(a_codec).unwrap();
        a_stream.set_parameters(&a_enc);
        let a_idx = a_stream.index();

        octx.write_header().unwrap();
        let v_tb = octx.stream(v_idx).unwrap().time_base();
        let a_tb = octx.stream(a_idx).unwrap().time_base();

        let emit = |pkt: &mut ffmpeg::Packet,
                    idx: usize,
                    src_tb: (i32, i32),
                    dst_tb: ffmpeg::Rational,
                    shift_ms: i64,
                    octx: &mut ffmpeg::format::context::Output| {
            pkt.set_stream(idx);
            pkt.rescale_ts(src_tb, dst_tb);
            let shift = (shift_ms * i64::from(dst_tb.1)) / (1000 * i64::from(dst_tb.0));
            if let Some(p) = pkt.pts() {
                pkt.set_pts(Some(p + shift));
            }
            if let Some(d) = pkt.dts() {
                pkt.set_dts(Some(d + shift));
            }
            pkt.write_interleaved(octx).unwrap();
        };

        for i in 0..(duration_secs * 30) {
            let mut frame = ffmpeg::frame::Video::new(ffmpeg::format::Pixel::YUV420P, 64, 64);
            frame.data_mut(0).fill(128);
            frame.data_mut(1).fill(128);
            frame.data_mut(2).fill(128);
            frame.set_pts(Some(i as i64));
            v_enc.send_frame(&frame).unwrap();
            let mut pkt = ffmpeg::Packet::empty();
            while v_enc.receive_packet(&mut pkt).is_ok() {
                emit(&mut pkt, v_idx, (1, 30), v_tb, video_start_ms, &mut octx);
            }
        }
        v_enc.send_eof().unwrap();
        let mut pkt = ffmpeg::Packet::empty();
        while v_enc.receive_packet(&mut pkt).is_ok() {
            emit(&mut pkt, v_idx, (1, 30), v_tb, video_start_ms, &mut octx);
        }

        let sr = src_rate as usize;
        let chunk = (sr * 32) / 1000;
        let total = duration_secs * sr;
        let mut seed = 98_765_u32;
        let mut sent = 0usize;
        while sent < total {
            let n = chunk.min(total - sent);
            let t_ms = (sent * 1000) / sr;
            let mut frame = ffmpeg::frame::Audio::new(
                ffmpeg::format::Sample::I16(ffmpeg::format::sample::Type::Packed),
                n,
                layout,
            );
            frame.set_rate(src_rate);
            frame.set_pts(Some(sent as i64));
            let plane = frame.plane_mut::<i16>(0);
            for s in 0..n {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let sample = (seed >> 16) as i16;
                for ch in 0..channels {
                    plane[s * channels + ch] = sample;
                }
            }
            if !drop_range_ms.is_some_and(|(lo, hi)| t_ms >= lo && t_ms < hi) {
                a_enc.send_frame(&frame).unwrap();
                let mut apkt = ffmpeg::Packet::empty();
                while a_enc.receive_packet(&mut apkt).is_ok() {
                    emit(
                        &mut apkt,
                        a_idx,
                        (1, src_rate as i32),
                        a_tb,
                        audio_start_ms,
                        &mut octx,
                    );
                }
            }
            sent += n;
        }
        a_enc.send_eof().unwrap();
        let mut apkt = ffmpeg::Packet::empty();
        while a_enc.receive_packet(&mut apkt).is_ok() {
            emit(
                &mut apkt,
                a_idx,
                (1, src_rate as i32),
                a_tb,
                audio_start_ms,
                &mut octx,
            );
        }
        octx.write_trailer().unwrap();
    }

    /// Loopback HTTP server serving `200 OK` + `Accept-Ranges: none` so FFmpeg sets
    /// `AVIOContext.seekable == 0` while tracking reopen counts.
    pub struct NonSeekableHttpStream {
        addr: SocketAddr,
        url: PathBuf,
        opens: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        server: Option<JoinHandle<()>>,
    }

    impl NonSeekableHttpStream {
        pub fn new(name: &str, payload: Vec<u8>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let url = PathBuf::from(format!("http://{addr}/{name}"));
            let opens = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let (t_opens, t_stop) = (opens.clone(), stop.clone());
            let server = std::thread::spawn(move || {
                let mut handlers = Vec::new();
                let payload = Arc::new(payload);
                while let Ok((mut stream, _)) = listener.accept() {
                    if t_stop.load(Ordering::Acquire) {
                        break;
                    }
                    t_opens.fetch_add(1, Ordering::AcqRel);
                    let data = payload.clone();
                    handlers.push(std::thread::spawn(move || {
                        let mut req = [0u8; 4096];
                        let _ = stream.read(&mut req);
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n\
                             Content-Length: {}\r\nAccept-Ranges: none\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        if stream.write_all(hdr.as_bytes()).is_ok() {
                            let _ = stream.write_all(&data);
                        }
                        let _ = stream.flush();
                        let _ = stream.shutdown(std::net::Shutdown::Write);
                    }));
                }
                for h in handlers {
                    let _ = h.join();
                }
            });
            Self {
                addr,
                url,
                opens,
                stop,
                server: Some(server),
            }
        }

        pub fn path(&self) -> &Path {
            &self.url
        }

        pub fn open_count(&self) -> usize {
            self.opens.load(Ordering::Acquire)
        }
    }

    impl Drop for NonSeekableHttpStream {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            let _ = std::net::TcpStream::connect(self.addr);
            if let Some(server) = self.server.take() {
                let _ = server.join();
            }
        }
    }
}
