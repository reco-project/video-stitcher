//! Imported camera views and caller-owned outputs preserve pixels, timestamps, and residency.
#![cfg(feature = "gpu")]

use std::sync::{Arc, Mutex};

use reco_core::calibration::{Calibration, Framing, Lens};
use reco_core::geometry::RenderPose;
use reco_core::gpu::yuv_stack_packer::{OutputTileSize, StackGridLayout};
use reco_core::gpu::{GpuContext, OutputFormat, yuv_converter::YuvConverter};
use reco_core::render::renderer::{GpuPixelFormat, InputFormat};
use reco_core::render::viewport::ViewportSize;
use reco_core::session::{Session, SessionConfig, SessionError, SinkOptions};
use reco_core::sink::{OutputFrame, OutputSink, PixelFormat, SinkError, SinkInput};
use reco_core::source::{FrameSet, Nv12Data, StreamLayout};
use reco_core::stitch::{CpuExecutor, Executor};

type Captured = Arc<Mutex<Vec<(Vec<u8>, Option<i64>)>>>;

struct Cap(Captured, PixelFormat);
impl OutputSink for Cap {
    fn name(&self) -> &str {
        "cap"
    }
    fn wants(&self) -> SinkInput {
        SinkInput::CpuBytes(self.1)
    }
    fn consume(&mut self, f: OutputFrame<'_>) -> Result<(), SinkError> {
        assert_eq!(f.format, self.1);
        self.0.lock().unwrap().push((f.data.to_vec(), f.pts_us));
        Ok(())
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        Ok(())
    }
}

fn gpu() -> Option<GpuContext> {
    static GPU: std::sync::OnceLock<Result<GpuContext, reco_core::gpu::GpuError>> =
        std::sync::OnceLock::new();
    match GPU.get_or_init(GpuContext::new_blocking).clone() {
        Ok(g) => Some(g),
        Err(reco_core::gpu::GpuError::NoAdapter | reco_core::gpu::GpuError::AdapterRequest(_)) => {
            assert!(std::env::var_os("RECO_REQUIRE_GPU").is_none());
            None
        }
        Err(e) => panic!("gpu init: {e}"),
    }
}

fn cal(n: usize) -> Calibration {
    let lenses = vec![Lens::flat(64, 32); n];
    if n == 1 {
        Calibration::new(
            lenses,
            reco_core::projection::Cylinder::symmetric_deg(180.0, 90.0),
            Framing::default(),
        )
    } else {
        Calibration::new(
            lenses,
            reco_core::projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        )
    }
}

fn nv12_session(g: &GpuContext, sizes: &[(u32, u32)]) -> (Session, Captured) {
    mk_session(
        g,
        sizes,
        InputFormat::Nv12,
        OutputFormat::Rgba8Unorm,
        (128, 72),
    )
}

fn data_for(sizes: &[(u32, u32)], f: u8) -> Vec<Arc<Nv12Data>> {
    sizes
        .iter()
        .enumerate()
        .map(|(c, &s)| img(s, c, f))
        .collect()
}

fn mk_session(
    g: &GpuContext,
    sizes: &[(u32, u32)],
    inp: InputFormat,
    out: OutputFormat,
    (w, h): (u32, u32),
) -> (Session, Captured) {
    let mut s = Session::with_gpu(
        g.clone(),
        SessionConfig {
            calibration: cal(sizes.len()),
            viewport_size: ViewportSize {
                width: w,
                height: h,
            },
            stream_layout: StreamLayout::separate(sizes.to_vec()),
            input_format: inp,
            output_format: out,
        },
    )
    .unwrap();
    s.set_constrained_look(false);
    let cap = Captured::default();
    let pf = if out == OutputFormat::Rgb10a2Unorm {
        PixelFormat::P010
    } else {
        PixelFormat::Nv12
    };
    s.add_sink(Box::new(Cap(cap.clone(), pf)), SinkOptions::inline_lossy())
        .unwrap();
    (s, cap)
}

fn tex(
    g: &GpuContext,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    view_formats: &[wgpu::TextureFormat],
) -> wgpu::Texture {
    let size = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };
    g.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats,
    })
}

fn out_tex(g: &GpuContext, w: u32, h: u32) -> wgpu::Texture {
    let u = wgpu::TextureUsages::RENDER_ATTACHMENT
        | wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::TEXTURE_BINDING;
    tex(g, w, h, wgpu::TextureFormat::Rgba8Unorm, u, &[])
}

fn read_rgba(g: &GpuContext, t: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (t.width(), t.height());
    let pad =
        (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buf = g.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(pad) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = g.device().create_command_encoder(&Default::default());
    let layout = wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(pad),
        rows_per_image: Some(h),
    };
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout,
        },
        t.size(),
    );
    g.queue().submit([enc.finish()]);
    let (slice, (tx, rx)) = (buf.slice(..), std::sync::mpsc::sync_channel(1));
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    g.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    rx.recv().unwrap().unwrap();
    let m = slice.get_mapped_range();
    let out = (0..h as usize)
        .flat_map(|r| &m[r * pad as usize..r * pad as usize + (w * 4) as usize])
        .copied()
        .collect();
    drop(m);
    buf.unmap();
    out
}

fn img((w, h): (u32, u32), cam: usize, f: u8) -> Arc<Nv12Data> {
    let y = (0..h)
        .flat_map(|r| {
            (0..w).map(move |c| {
                32 + ((c * 70 / w + r * 40 / h + cam as u32 * 40 + u32::from(f) * 21) % 180) as u8
            })
        })
        .collect();
    Arc::new(Nv12Data {
        size: (w, h),
        y,
        uv: [100 + cam as u8 * 40, 155 - f * 5].repeat((w * h / 4) as usize),
    })
}

fn upload(
    g: &GpuContext,
    w: u32,
    h: u32,
    fmt: wgpu::TextureFormat,
    data: &[u8],
    row: u32,
) -> wgpu::Texture {
    let t = tex(
        g,
        w,
        h,
        fmt,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        &[],
    );
    let layout = wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(row),
        rows_per_image: None,
    };
    g.queue()
        .write_texture(t.as_image_copy(), data, layout, t.size());
    t
}

fn views(
    g: &GpuContext,
    d: &Nv12Data,
    fmt: GpuPixelFormat,
) -> (wgpu::TextureView, wgpu::TextureView) {
    let conv = |b: &[u8]| {
        if fmt == GpuPixelFormat::P010 {
            b.iter()
                .flat_map(|&v| ((u16::from(v) * 257) & 0xffc0).to_le_bytes())
                .collect()
        } else {
            b.to_vec()
        }
    };
    let ((w, h), bps) = (d.size, fmt.bytes_per_sample() as u32);
    let y = upload(g, w, h, fmt.y_format(), &conv(&d.y), w * bps);
    let uv = upload(g, w / 2, h / 2, fmt.uv_format(), &conv(&d.uv), w * bps);
    (
        y.create_view(&Default::default()),
        uv.create_view(&Default::default()),
    )
}

#[test]
fn caller_owned_outputs_preserve_images_conversion_and_srgb_unorm_views() {
    let Some(g) = gpu() else { return };
    for sizes in [vec![(64, 32)], vec![(64, 32), (128, 16)]] {
        let ((mut direct, _), (mut reference, expected)) =
            (nv12_session(&g, &sizes), nv12_session(&g, &sizes));
        let (mut conv, mut conv_out, mut outputs, mut last) = (
            YuvConverter::new(&g, 128, 72).unwrap(),
            Vec::new(),
            Vec::new(),
            None,
        );
        for i in 0..4u8 {
            let data = data_for(&sizes, i);
            let pose = RenderPose {
                yaw: f32::from(i) * 0.1 - 0.2,
                pitch: 0.04,
                fov_degrees: 58.0 + f32::from(i) * 2.0,
            };
            reference
                .render_frame(&FrameSet::Nv12(data.clone()), pose, None)
                .unwrap();
            let target = out_tex(&g, 128, 72);
            let frame = direct
                .prepare_preview_frame(FrameSet::Nv12(data), Default::default(), &[0; 2])
                .unwrap();
            last = Some(
                direct
                    .render_to_view(&frame, pose, &target.create_view(&Default::default()))
                    .unwrap(),
            );
            let empty = g
                .device()
                .create_command_encoder(&Default::default())
                .finish();
            if let Some((b, _)) = conv.convert_and_readback(&g, &target, empty, None).unwrap() {
                conv_out.push(b.to_vec());
            }
            outputs.push(target);
        }
        while let Some((b, _)) = conv.flush_pending(&g).unwrap() {
            conv_out.push(b.to_vec());
        }
        reference.finish().unwrap();
        g.device()
            .poll(wgpu::PollType::Wait {
                submission_index: last,
                timeout: Some(std::time::Duration::from_secs(10)),
            })
            .unwrap();
        let rb: Vec<_> = outputs.iter().map(|t| read_rgba(&g, t)).collect();
        assert!(
            rb.iter().all(|px| px.chunks_exact(4).any(|p| p[0] > 16))
                && rb.windows(2).all(|w| w[0] != w[1])
                && direct.frame_count() == 0
        );
        assert_eq!(
            conv_out,
            expected
                .lock()
                .unwrap()
                .iter()
                .map(|(b, _)| b.clone())
                .collect::<Vec<_>>()
        );
    }

    let (mut s, _) = nv12_session(&g, &[(64, 32); 2]);
    let data = img((64, 32), 0, 2);
    let (y_view, _) = views(&g, &data, GpuPixelFormat::Nv12);
    let host = s
        .prepare_preview_frame(FrameSet::Nv12(vec![data; 2]), Default::default(), &[0; 2])
        .unwrap();
    let p0 = RenderPose::default();
    for bad in [
        out_tex(&g, 64, 72),
        out_tex(&g, 128, 64),
        tex(
            &g,
            128,
            72,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
            &[],
        ),
        tex(
            &g,
            128,
            72,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING,
            &[],
        ),
    ] {
        assert!(
            s.render_to_view(&host, p0, &bad.create_view(&Default::default()))
                .is_err()
        );
    }
    assert!(s.render_to_view(&host, p0, &y_view).is_err());
    let target = out_tex(&g, 128, 72);
    s.render_to_view(&host, p0, &target.create_view(&Default::default()))
        .unwrap();
    let u = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
    let srgb = tex(
        &g,
        128,
        72,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        u,
        &[wgpu::TextureFormat::Rgba8Unorm],
    );
    let view = srgb.create_view(&wgpu::TextureViewDescriptor {
        format: Some(wgpu::TextureFormat::Rgba8Unorm),
        ..Default::default()
    });
    s.render_to_view(&host, p0, &view).unwrap();
    assert_eq!(read_rgba(&g, &srgb), read_rgba(&g, &target));
}

#[test]
fn imported_planes_match_host_timestamps_residency_ten_bit_and_validation() {
    let Some(g) = gpu() else { return };
    let has_16 = g
        .device()
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
    let p0 = RenderPose::default();
    for sizes in [vec![(64, 32)], vec![(64, 32); 2], vec![(64, 32), (128, 16)]] {
        for fmt in [GpuPixelFormat::Nv12, GpuPixelFormat::P010] {
            if fmt == GpuPixelFormat::P010 && !has_16 {
                continue;
            }
            let ((mut r, exp), (mut imp, act)) =
                (nv12_session(&g, &sizes), nv12_session(&g, &sizes));
            for f in 0..4u8 {
                let pose = RenderPose {
                    yaw: [-0.4, 0.0, 0.4][f as usize % 3],
                    pitch: 0.0,
                    fov_degrees: 70.0,
                };
                let (pts, data) = (Some(i64::from(f) * 33_333), data_for(&sizes, f));
                let host = FrameSet::Nv12(data.clone());
                r.render_frame(&host, pose, pts).unwrap();
                if f == 2 {
                    imp.render_frame(&host, pose, pts).unwrap();
                } else {
                    let pl: Vec<_> = data.iter().map(|d| views(&g, d, fmt)).collect();
                    let refs: Vec<_> = pl.iter().map(|(y, uv)| (y, uv)).collect();
                    imp.render_frame_imported_nv12(&refs, pose, pts).unwrap();
                }
            }
            r.finish().unwrap();
            imp.finish().unwrap();
            let (eg, ag, tol) = (
                exp.lock().unwrap(),
                act.lock().unwrap(),
                if fmt == GpuPixelFormat::P010 { 2 } else { 0 },
            );
            assert!(imp.frame_count() == 4 && eg[0].0 != eg[1].0);
            assert!(ag.iter().zip(eg.iter()).all(|((a, at), (b, bt))| at == bt
                && a.iter().zip(b).all(|(x, y)| x.abs_diff(*y) <= tol)));
        }
        let (mut s, cap) = nv12_session(&g, &sizes);
        let host = FrameSet::Nv12(data_for(&sizes, 0));
        let other: Vec<_> = data_for(&sizes, 3)
            .iter()
            .map(|d| views(&g, d, GpuPixelFormat::Nv12))
            .collect();
        let refs: Vec<_> = other.iter().map(|(y, uv)| (y, uv)).collect();
        s.render_frame(&host, p0, Some(0)).unwrap();
        s.render_frame_imported_nv12(&refs, p0, Some(33_333))
            .unwrap();
        s.render_frame(&host, p0, Some(66_667)).unwrap();
        s.finish().unwrap();
        let out = cap.lock().unwrap();
        assert!(out[0].0 != out[1].0 && out[0].0 == out[2].0);
    }

    if has_16 {
        let (w, h) = (64u32, 32u32);
        let (mut s, cap) = mk_session(
            &g,
            &[(w, h)],
            InputFormat::Nv12,
            OutputFormat::Rgb10a2Unorm,
            (w, h),
        );
        let uv_b = (512u16 << 6).to_le_bytes().repeat((w * h / 2) as usize);
        let uv = upload(
            &g,
            w / 2,
            h / 2,
            GpuPixelFormat::P010.uv_format(),
            &uv_b,
            w * 2,
        )
        .create_view(&Default::default());
        for code in [512u16, 513] {
            let y_b = (code << 6).to_le_bytes().repeat((w * h) as usize);
            let y = upload(&g, w, h, GpuPixelFormat::P010.y_format(), &y_b, w * 2)
                .create_view(&Default::default());
            s.render_frame_imported_nv12(&[(&y, &uv)], p0, Some(i64::from(code)))
                .unwrap();
        }
        s.finish().unwrap();
        let c = ((h / 2 * w + w / 2) * 2) as usize;
        for ((bytes, t), code) in cap.lock().unwrap().iter().zip([512u16, 513]) {
            assert_eq!(
                (*t, u16::from_le_bytes(bytes[c..c + 2].try_into().unwrap())),
                (Some(i64::from(code)), code << 6)
            );
        }
    }

    let (mut s, out) = nv12_session(&g, &[(64, 32); 2]);
    let (y, uv) = views(&g, &img((64, 32), 0, 0), GpuPixelFormat::Nv12);
    let (wy, wuv) = views(&g, &img((128, 16), 0, 0), GpuPixelFormat::Nv12);
    for bad in [
        vec![],
        vec![(&y, &uv)],
        vec![(&y, &uv); 3],
        vec![(&y, &uv), (&wy, &wuv)],
        vec![(&y, &uv), (&y, &y)],
    ] {
        assert!(s.render_frame_imported_nv12(&bad, p0, Some(0)).is_err() && s.frame_count() == 0);
    }
    if has_16 {
        let (y16, uv16) = views(&g, &img((64, 32), 1, 0), GpuPixelFormat::P010);
        assert!(
            s.render_frame_imported_nv12(&[(&y, &uv), (&y16, &uv16)], p0, None)
                .is_err()
        );
    }
    assert!(out.lock().unwrap().is_empty());
    for fmt in [InputFormat::Rgba, InputFormat::Yuv420p] {
        let (mut bad, _) = mk_session(&g, &[(64, 32); 2], fmt, OutputFormat::Rgba8Unorm, (128, 72));
        assert!(
            bad.render_frame_imported_nv12(&[(&y, &uv); 2], p0, None)
                .is_err()
        );
    }
    let mut cpu = Session::with_executor(Executor::Cpu(Box::new(
        CpuExecutor::new(
            cal(2),
            ViewportSize {
                width: 128,
                height: 72,
            },
            vec![(64, 32); 2],
            false,
        )
        .unwrap(),
    )));
    assert!(matches!(
        cpu.render_frame_imported_nv12(&[(&y, &uv); 2], p0, None),
        Err(SessionError::RequiresGpu)
    ));

    for (sizes, ok) in [
        (vec![(64, 32)], false),
        (vec![(64, 32); 2], true),
        (vec![(64, 32), (128, 16)], false),
    ] {
        let (mut s, _) = nv12_session(&g, &sizes);
        assert_eq!(
            s.enable_gpu_stacked_replay(
                StackGridLayout::vstack(64, 32, 2).unwrap(),
                OutputTileSize::unscaled(64, 32)
            )
            .is_ok(),
            ok
        );
        let pl: Vec<_> = data_for(&sizes, 0)
            .iter()
            .map(|d| views(&g, d, GpuPixelFormat::Nv12))
            .collect();
        let refs: Vec<_> = pl.iter().map(|(y, uv)| (y, uv)).collect();
        s.render_frame_imported_nv12(&refs, p0, None).unwrap();
        s.finish().unwrap();
    }
}
