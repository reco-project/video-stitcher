//! Replay recording writers for host [`FrameSource`] passthrough and GPU-packed atlases.

use super::encoder::{
    PreparedStackedEncoder, StackedEncodeError, StackedEncoder, StackedEncoderConfig,
};
use super::{GridLayout, StackError};
use crate::ffmpeg::{ColorMetadata, encoder::EncodeError};
#[cfg(feature = "gpu")]
use reco_core::gpu::yuv_stack_packer::StackedAtlas;
use reco_core::render::color::YuvMatrix;
#[cfg(feature = "gpu")]
use reco_core::session::StackedReplayGpuRecorder as CoreStackedGpuRecorder;
use reco_core::session::StackedReplayHostRecorder as CoreStackedHostRecorder;
use reco_core::source::{
    FrameSet, FrameSource, SourceError, SourceFrame, SourceInfo, UpstreamDecodeStats, Yuv420pFrame,
};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Shared completion probe reporting whether a best-effort replay recorder wrote at least
/// one frame with zero write, flush, readback, or finalization errors and cleanly closed
/// its output container.
#[derive(Clone, Debug)]
pub struct ReplayCompletion {
    finalized_cleanly: Arc<AtomicBool>,
}

impl ReplayCompletion {
    fn new() -> Self {
        Self {
            finalized_cleanly: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Returns `true` only after the recorder finalized cleanly with at least one recorded
    /// frame and no preceding I/O, packing, or readback errors.
    pub fn finalized_cleanly(&self) -> bool {
        self.finalized_cleanly.load(Ordering::Acquire)
    }
}

/// A frame source exposing stream colourimetry tags for raw replay recording.
pub trait ReplaySource: FrameSource {
    /// Colourimetry tags carried by the source stream, if available.
    fn replay_color_metadata(&self) -> ColorMetadata {
        ColorMetadata::default()
    }
}

pub(crate) fn configure_replay_color(
    config: &mut StackedEncoderConfig,
    source: &dyn FrameSource,
    source_metadata: ColorMetadata,
) -> Result<(), EncodeError> {
    let source_yuv = source.yuv_color();
    let matrix = source_yuv.matrix;
    let effective_metadata = source_metadata.fallback_from_yuv_color(source_yuv);
    let requested = config.inner.color_metadata.normalized();
    if requested.space.is_some() {
        let requested_matrix = requested.matrix().map_err(EncodeError::InvalidConfig)?;
        if requested_matrix != matrix {
            return Err(EncodeError::InvalidConfig(format!(
                "replay color matrix {requested_matrix:?} differs from source matrix {matrix:?}"
            )));
        }
    }
    config.full_range = source.is_full_range();
    config.inner.color_metadata = if matrix != YuvMatrix::Bt709 || requested.space.is_some() {
        effective_metadata.with_matrix(matrix)
    } else {
        effective_metadata
    };
    Ok(())
}

/// Shared best-effort stacked replay writer with periodic flush and safe finish-on-drop.
struct ReplayWriter {
    encoder: Option<StackedEncoder>,
    frames_recorded: u64,
    flush_interval: u64,
    failed: bool,
    completion: ReplayCompletion,
}

impl ReplayWriter {
    fn new(encoder: StackedEncoder) -> Self {
        Self {
            encoder: Some(encoder),
            frames_recorded: 0,
            flush_interval: 30,
            failed: false,
            completion: ReplayCompletion::new(),
        }
    }

    fn completion(&self) -> ReplayCompletion {
        self.completion.clone()
    }

    fn mark_failed(&mut self) {
        self.failed = true;
        self.completion
            .finalized_cleanly
            .store(false, Ordering::Release);
    }

    fn record_step(
        &mut self,
        label: &str,
        write: impl FnOnce(&mut StackedEncoder) -> Result<(), StackedEncodeError>,
    ) {
        let Some(enc) = self.encoder.as_mut() else {
            return;
        };
        match write(enc) {
            Ok(()) => {
                self.frames_recorded += 1;
                if self.frames_recorded.is_multiple_of(self.flush_interval)
                    && let Err(e) = enc.flush()
                {
                    log::warn!("{label}: flush failed ({e})");
                    self.mark_failed();
                }
            }
            Err(e) => {
                log::warn!(
                    "{label}: write failed after {} frames ({e}); disabling replay",
                    self.frames_recorded
                );
                self.mark_failed();
                self.encoder = None;
            }
        }
    }

    fn flush(&mut self, label: &str) {
        if let Some(enc) = self.encoder.as_mut()
            && let Err(e) = enc.flush()
        {
            log::warn!("{label}: flush failed ({e})");
            self.mark_failed();
        }
    }

    fn finish(&mut self, label: &str) -> Result<(), StackedEncodeError> {
        if let Some(mut enc) = self.encoder.take() {
            match enc.finish() {
                Ok(()) => {
                    log::info!("{label}: finished ({} frames)", self.frames_recorded);
                    if !self.failed && self.frames_recorded > 0 {
                        self.completion
                            .finalized_cleanly
                            .store(true, Ordering::Release);
                    }
                    Ok(())
                }
                Err(e) => {
                    self.mark_failed();
                    Err(e)
                }
            }
        } else {
            Ok(())
        }
    }
}

/// Shared host-memory 2-camera YUV replay packer/writer used by both
/// [`HostReplayRecorder`] and [`ReplayRecordingSource`].
struct HostReplaySink {
    writer: ReplayWriter,
    rotations: [i32; 2],
    full_range: bool,
    warned_non_yuv420p: bool,
}

impl HostReplaySink {
    fn new(encoder: StackedEncoder, rotations: [i32; 2], full_range: bool) -> Self {
        Self {
            writer: ReplayWriter::new(encoder),
            rotations,
            full_range,
            warned_non_yuv420p: false,
        }
    }

    fn record(&mut self, frame: &FrameSet) -> Duration {
        if self.writer.encoder.is_none() {
            return Duration::ZERO;
        }
        let t0 = Instant::now();
        let rotations = self.rotations;
        match frame {
            FrameSet::Yuv420p(cams) if cams.len() == 2 => {
                let to_frame = |c: &reco_core::source::Yuv420pData, rot: i32| {
                    rotate_yuv420p_frame(
                        Yuv420pFrame {
                            y: c.y.clone(),
                            u: c.u.clone(),
                            v: c.v.clone(),
                            width: c.size.0,
                            height: c.size.1,
                            timestamp_us: 0,
                        },
                        rot,
                    )
                };
                let (left, right) = (
                    to_frame(&cams[0], rotations[0]),
                    to_frame(&cams[1], rotations[1]),
                );
                self.writer.record_step("Replay recording", |enc| {
                    enc.push(&[Some(&left), Some(&right)])
                });
            }
            FrameSet::Nv12(cams) if cams.len() == 2 => {
                let to_frame = |c: &reco_core::source::Nv12Data, rot: i32| {
                    let (cw, ch) = c.size();
                    let (w, h) = (cw as usize, ch as usize);
                    let y_src = c.y_plane();
                    let y_stride = c.y_stride();
                    let y = if y_stride == w {
                        y_src[..w * h].to_vec()
                    } else {
                        let mut out = Vec::with_capacity(w * h);
                        for r in 0..h {
                            out.extend_from_slice(&y_src[r * y_stride..r * y_stride + w]);
                        }
                        out
                    };
                    let uv_src = c.uv_plane();
                    let uv_stride = c.uv_stride();
                    let pairs = (w / 2) * (h / 2);
                    let mut u = Vec::with_capacity(pairs);
                    let mut v = Vec::with_capacity(pairs);
                    for r in 0..(h / 2) {
                        for pair in uv_src[r * uv_stride..r * uv_stride + w].chunks_exact(2) {
                            u.push(pair[0]);
                            v.push(pair[1]);
                        }
                    }
                    rotate_yuv420p_frame(
                        Yuv420pFrame {
                            y,
                            u,
                            v,
                            width: cw,
                            height: ch,
                            timestamp_us: 0,
                        },
                        rot,
                    )
                };
                let (left, right) = (
                    to_frame(&cams[0], rotations[0]),
                    to_frame(&cams[1], rotations[1]),
                );
                self.writer.record_step("Replay recording", |enc| {
                    enc.push(&[Some(&left), Some(&right)])
                });
            }
            FrameSet::P010(cams) if cams.len() == 2 => {
                let full_range = self.full_range;
                let to_frame = |c: &reco_core::source::P010Data, rot: i32| {
                    let y: Vec<u8> = c
                        .y
                        .iter()
                        .map(|&s| {
                            reco_core::render::color::downsample_p010_to_u8(s, full_range, false)
                        })
                        .collect();
                    let pairs = c.uv.len() / 2;
                    let mut u = Vec::with_capacity(pairs);
                    let mut v = Vec::with_capacity(pairs);
                    for pair in c.uv.chunks_exact(2) {
                        u.push(reco_core::render::color::downsample_p010_to_u8(
                            pair[0], full_range, true,
                        ));
                        v.push(reco_core::render::color::downsample_p010_to_u8(
                            pair[1], full_range, true,
                        ));
                    }
                    rotate_yuv420p_frame(
                        Yuv420pFrame {
                            y,
                            u,
                            v,
                            width: c.size.0,
                            height: c.size.1,
                            timestamp_us: 0,
                        },
                        rot,
                    )
                };
                let (left, right) = (
                    to_frame(&cams[0], rotations[0]),
                    to_frame(&cams[1], rotations[1]),
                );
                self.writer.record_step("Replay recording", |enc| {
                    enc.push(&[Some(&left), Some(&right)])
                });
            }
            _ => {
                if !self.warned_non_yuv420p {
                    log::warn!("replay recording: non-2-tile host YUV frame; disabling recording");
                    self.warned_non_yuv420p = true;
                    self.writer.mark_failed();
                    self.writer.encoder = None;
                }
                return Duration::ZERO;
            }
        }
        t0.elapsed()
    }

    fn flush(&mut self) {
        self.writer.flush("Replay recording");
    }

    fn finish(&mut self) -> Result<(), StackedEncodeError> {
        self.writer.finish("Replay recording")
    }
}

/// Session-attached host-memory stacked replay recorder (invoked once per rendered frame).
pub struct HostReplayRecorder {
    sink: HostReplaySink,
}

impl HostReplayRecorder {
    /// Validate layout and open the replay codec without creating `path`.
    pub fn prepare(
        source: &dyn FrameSource,
        path: &Path,
        config: StackedEncoderConfig,
        scale_requested: bool,
    ) -> Result<(PreparedStackedEncoder, [i32; 2], bool), StackedEncodeError> {
        let prepared =
            ReplayRecordingSource::prepare_encoder(source, path, config, scale_requested)?;
        let rotations = validated_replay_rotations(source)?;
        Ok((prepared, rotations, source.is_full_range()))
    }

    /// Open the replay container for a previously prepared host replay recorder,
    /// returning the recorder and a completion probe reporting clean finalization.
    pub fn open_prepared(
        prepared: PreparedStackedEncoder,
        rotations: [i32; 2],
        full_range: bool,
    ) -> Result<(Box<dyn CoreStackedHostRecorder>, ReplayCompletion), StackedEncodeError> {
        let encoder = prepared.open()?;
        let sink = HostReplaySink::new(encoder, rotations, full_range);
        let completion = sink.writer.completion();
        Ok((Box::new(Self { sink }), completion))
    }
}

impl CoreStackedHostRecorder for HostReplayRecorder {
    fn record_frame(&mut self, frames: &FrameSet) {
        let _ = self.sink.record(frames);
    }

    fn flush(&mut self) {
        self.sink.flush();
    }

    fn finish(&mut self) {
        if let Err(e) = self.sink.finish() {
            log::warn!("HostReplayRecorder: finish failed ({e})");
        }
    }
}

impl Drop for HostReplayRecorder {
    fn drop(&mut self) {
        <Self as CoreStackedHostRecorder>::finish(self);
    }
}

/// Decorator [`FrameSource`] that records 2-camera host YUV420P frames to a stacked replay file.
pub struct ReplayRecordingSource {
    inner: Box<dyn FrameSource>,
    sink: HostReplaySink,
    last_replay_duration: Duration,
}

fn validated_replay_rotations(inner: &dyn FrameSource) -> Result<[i32; 2], EncodeError> {
    let rots = inner.camera_rotations();
    let pair = [
        rots.first().copied().unwrap_or(0),
        rots.get(1).copied().unwrap_or(0),
    ];
    for rot in pair {
        if !matches!(rot.rem_euclid(360), 0 | 90 | 180 | 270) {
            return Err(EncodeError::InvalidConfig(format!(
                "unsupported camera rotation {rot}°"
            )));
        }
    }
    Ok(pair)
}

fn displayed_tile_size((w, h): (u32, u32), rotation: i32) -> (u32, u32) {
    if matches!(rotation.rem_euclid(360), 90 | 270) {
        (h, w)
    } else {
        (w, h)
    }
}

fn rotate_yuv420p_frame(frame: Yuv420pFrame, rotation: i32) -> Yuv420pFrame {
    let rot = rotation.rem_euclid(360);
    if rot == 0 {
        return frame;
    }
    let (w, h) = (frame.width as usize, frame.height as usize);
    let (uw, uh) = (w / 2, h / 2);
    // Leave malformed frames unrotated so the stacked encoder reports the mismatch
    // through its best-effort error path rather than indexing out of bounds.
    if !w.is_multiple_of(2)
        || !h.is_multiple_of(2)
        || frame.y.len() != w.saturating_mul(h)
        || frame.u.len() != uw.saturating_mul(uh)
        || frame.v.len() != uw.saturating_mul(uh)
    {
        return frame;
    }
    let (out_w, out_h) = displayed_tile_size((frame.width, frame.height), rot);
    Yuv420pFrame {
        y: crate::ffmpeg::decoder::rotate_plane_u8(&frame.y, w, h, rot),
        u: crate::ffmpeg::decoder::rotate_plane_u8(&frame.u, uw, uh, rot),
        v: crate::ffmpeg::decoder::rotate_plane_u8(&frame.v, uw, uh, rot),
        width: out_w,
        height: out_h,
        timestamp_us: frame.timestamp_us,
    }
}

impl ReplayRecordingSource {
    /// Wrap a [`ReplaySource`], configuring replay colourimetry from the source.
    pub fn wrap(
        inner: Box<dyn ReplaySource>,
        path: &Path,
        mut config: StackedEncoderConfig,
    ) -> Result<Self, StackedEncodeError> {
        configure_replay_color(&mut config, inner.as_ref(), inner.replay_color_metadata())?;
        let encoder = Self::open_encoder(inner.as_ref(), path, config)?;
        Ok(Self::with_encoder(inner, encoder))
    }

    /// Open a recorder for a 2-camera unstacked source without consuming it.
    pub(crate) fn open_encoder(
        inner: &dyn FrameSource,
        path: &Path,
        config: StackedEncoderConfig,
    ) -> Result<StackedEncoder, StackedEncodeError> {
        Self::prepare_encoder(inner, path, config, false)?.open()
    }

    /// Validate layout and open the replay codec without creating `path`.
    pub(crate) fn prepare_encoder(
        inner: &dyn FrameSource,
        path: &Path,
        config: StackedEncoderConfig,
        scale_requested: bool,
    ) -> Result<PreparedStackedEncoder, StackedEncodeError> {
        let info = inner.info();
        if info.layout.is_packed() {
            return Err(EncodeError::InvalidConfig(
                "stacked replay requires separate unstacked camera streams".into(),
            )
            .into());
        }
        let [first_raw, second_raw] = info.stream_sizes() else {
            return Err(
                EncodeError::InvalidConfig("stacked replay requires two cameras".into()).into(),
            );
        };
        let rotations = validated_replay_rotations(inner)?;
        let first = displayed_tile_size(*first_raw, rotations[0]);
        let second = displayed_tile_size(*second_raw, rotations[1]);
        if second != first {
            return Err(StackError::TileDimensionMismatch {
                index: 1,
                got_w: second.0,
                got_h: second.1,
                expected_w: first.0,
                expected_h: first.1,
            }
            .into());
        }
        let layout = GridLayout::vstack(first.0, first.1, 2).ok_or_else(|| {
            StackError::TileDimensionMismatch {
                index: 0,
                got_w: first.0,
                got_h: first.1,
                expected_w: (first.0 / 2) * 2,
                expected_h: (first.1 / 2) * 2,
            }
        })?;
        StackedEncoder::prepare(layout, path, config, false, scale_requested)
    }

    pub(crate) fn with_encoder(inner: Box<dyn FrameSource>, encoder: StackedEncoder) -> Self {
        let rots = inner.camera_rotations();
        let rotations = [
            rots.first().copied().unwrap_or(0),
            rots.get(1).copied().unwrap_or(0),
        ];
        let full_range = inner.is_full_range();
        Self {
            inner,
            sink: HostReplaySink::new(encoder, rotations, full_range),
            last_replay_duration: Duration::ZERO,
        }
    }

    /// Finalize the replay file; subsequent frames pass through unrecorded.
    pub fn finish(&mut self) -> Result<(), StackedEncodeError> {
        self.sink.finish()
    }

    /// Number of frames recorded to the replay file.
    pub fn frames_recorded(&self) -> u64 {
        self.sink.writer.frames_recorded
    }

    fn record(&mut self, frame: &FrameSet) -> Duration {
        self.sink.record(frame)
    }
}

impl FrameSource for ReplayRecordingSource {
    fn info(&self) -> SourceInfo {
        self.inner.info()
    }
    fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        self.last_replay_duration = Duration::ZERO;
        let frame = self.inner.next_frame()?;
        if let Some(ref f) = frame {
            self.last_replay_duration = self.record(&f.images);
        }
        Ok(frame)
    }
    fn try_next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
        self.last_replay_duration = Duration::ZERO;
        let frame = self.inner.try_next_frame()?;
        if let Some(ref f) = frame {
            self.last_replay_duration = self.record(&f.images);
        }
        Ok(frame)
    }
    fn is_gpu_resident(&self) -> bool {
        self.inner.is_gpu_resident()
    }
    fn is_live(&self) -> bool {
        self.inner.is_live()
    }
    #[cfg(feature = "gpu")]
    fn input_format(&self) -> reco_core::render::renderer::InputFormat {
        self.inner.input_format()
    }
    fn is_exhausted(&self) -> bool {
        self.inner.is_exhausted()
    }
    fn sample_format(&self) -> reco_core::render::color::YuvSampleFormat {
        self.inner.sample_format()
    }
    fn yuv_matrix(&self) -> YuvMatrix {
        self.inner.yuv_matrix()
    }
    fn is_full_range(&self) -> bool {
        self.inner.is_full_range()
    }
    fn yuv_color(&self) -> reco_core::render::color::YuvColor {
        self.inner.yuv_color()
    }
    #[cfg(feature = "gpu")]
    fn gpu_pixel_formats(&self) -> Vec<reco_core::render::renderer::GpuPixelFormat> {
        self.inner.gpu_pixel_formats()
    }
    #[cfg(all(feature = "gpu", target_os = "windows"))]
    fn d3d11_device(&self) -> Option<reco_core::source::RetainedD3d11Device> {
        self.inner.d3d11_device()
    }
    fn camera_rotations(&self) -> Vec<i32> {
        self.inner.camera_rotations()
    }
    fn take_last_replay_duration(&mut self) -> Duration {
        std::mem::take(&mut self.last_replay_duration)
            .saturating_add(self.inner.take_last_replay_duration())
    }
    fn upstream_stats(&self) -> Option<UpstreamDecodeStats> {
        self.inner.upstream_stats()
    }
}

impl Drop for ReplayRecordingSource {
    fn drop(&mut self) {
        if let Err(e) = self.finish() {
            log::warn!("replay recording finalize failed: {e}");
        }
    }
}

/// GPU-pack atlas recorder forwarding pre-packed [`StackedAtlas`] planes to [`StackedEncoder`].
#[cfg(feature = "gpu")]
pub struct GpuAtlasRecorder {
    writer: ReplayWriter,
    atlas_size: (u32, u32),
}

#[cfg(feature = "gpu")]
impl GpuAtlasRecorder {
    /// Open a GPU-pack atlas recorder for `atlas_width × atlas_height`.
    pub fn open(
        path: &Path,
        config: StackedEncoderConfig,
        atlas_width: u32,
        atlas_height: u32,
    ) -> Result<Box<dyn CoreStackedGpuRecorder>, StackedEncodeError> {
        let prepared = Self::prepare(path, config, atlas_width, atlas_height, false)?;
        let (recorder, _) = Self::open_prepared(prepared, atlas_width, atlas_height)?;
        Ok(recorder)
    }

    /// Prepare a GPU-pack atlas codec for `atlas_width × atlas_height` without creating `path`.
    pub fn prepare(
        path: &Path,
        config: StackedEncoderConfig,
        atlas_width: u32,
        atlas_height: u32,
        scale_requested: bool,
    ) -> Result<PreparedStackedEncoder, StackedEncodeError> {
        let layout = GridLayout::vstack(atlas_width, atlas_height, 1).ok_or_else(|| {
            StackError::TileDimensionMismatch {
                index: 0,
                got_w: atlas_width,
                got_h: atlas_height,
                expected_w: (atlas_width / 2) * 2,
                expected_h: (atlas_height / 2) * 2,
            }
        })?;
        StackedEncoder::prepare(layout, path, config, true, scale_requested)
    }

    /// Open the replay container for a previously prepared GPU-pack atlas recorder,
    /// returning the recorder and a completion probe reporting clean finalization.
    pub fn open_prepared(
        prepared: PreparedStackedEncoder,
        atlas_width: u32,
        atlas_height: u32,
    ) -> Result<(Box<dyn CoreStackedGpuRecorder>, ReplayCompletion), StackedEncodeError> {
        let encoder = prepared.open()?;
        let writer = ReplayWriter::new(encoder);
        let completion = writer.completion();
        Ok((
            Box::new(Self {
                writer,
                atlas_size: (atlas_width, atlas_height),
            }),
            completion,
        ))
    }
}

#[cfg(feature = "gpu")]
impl CoreStackedGpuRecorder for GpuAtlasRecorder {
    fn record_atlas(&mut self, atlas: &StackedAtlas<'_>) {
        if (atlas.width, atlas.height) != self.atlas_size {
            log::warn!(
                "GpuAtlasRecorder: atlas {}x{} != {}x{}; disabling recording",
                atlas.width,
                atlas.height,
                self.atlas_size.0,
                self.atlas_size.1
            );
            self.writer.mark_failed();
            self.writer.encoder = None;
            return;
        }
        self.writer.record_step("GpuAtlasRecorder", |enc| {
            enc.push_prepacked_yuv420p(atlas.y, atlas.u, atlas.v)
        });
    }

    fn mark_error(&mut self) {
        self.writer.mark_failed();
    }

    fn flush(&mut self) {
        self.writer.flush("GpuAtlasRecorder");
    }

    fn finish(&mut self) {
        if let Err(e) = self.writer.finish("GpuAtlasRecorder") {
            log::warn!("GpuAtlasRecorder: finish failed ({e})");
        }
    }
}

#[cfg(feature = "gpu")]
impl Drop for GpuAtlasRecorder {
    fn drop(&mut self) {
        <Self as CoreStackedGpuRecorder>::finish(self);
    }
}

/// Convenience constructor returning a boxed [`CoreStackedGpuRecorder`].
#[cfg(feature = "gpu")]
pub fn session_gpu_recorder(
    path: &Path,
    config: StackedEncoderConfig,
    atlas_width: u32,
    atlas_height: u32,
) -> Result<Box<dyn CoreStackedGpuRecorder>, StackedEncodeError> {
    GpuAtlasRecorder::open(path, config, atlas_width, atlas_height)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PollingSource {
        polls: usize,
        full_range: bool,
        stream_sizes: Vec<(u32, u32)>,
        color: reco_core::render::color::YuvColor,
    }

    impl FrameSource for PollingSource {
        fn info(&self) -> SourceInfo {
            SourceInfo {
                layout: reco_core::source::StreamLayout::separate(self.stream_sizes.clone()),
                fps: 30.0,
                fps_rational: Some((30, 1)),
                total_frames: None,
            }
        }
        fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            self.try_next_frame()
        }
        fn try_next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
            self.polls += 1;
            Ok(None)
        }
        fn is_exhausted(&self) -> bool {
            self.polls >= 2
        }
        fn is_full_range(&self) -> bool {
            self.full_range
        }
        fn yuv_color(&self) -> reco_core::render::color::YuvColor {
            reco_core::render::color::YuvColor {
                full_range: self.full_range,
                ..self.color
            }
        }
    }
    impl ReplaySource for PollingSource {}

    #[test]
    fn replay_wrapper_preserves_contract_and_validates_geometry_before_creating_file() {
        for full_range in [false, true] {
            let mut src = ReplayRecordingSource {
                inner: Box::new(PollingSource {
                    polls: 0,
                    full_range,
                    stream_sizes: vec![(2, 2); 2],
                    color: reco_core::render::color::YuvColor::default(),
                }),
                sink: HostReplaySink {
                    writer: ReplayWriter {
                        encoder: None,
                        frames_recorded: 0,
                        flush_interval: 1,
                        failed: false,
                        completion: ReplayCompletion::new(),
                    },
                    rotations: [0, 0],
                    full_range,
                    warned_non_yuv420p: false,
                },
                last_replay_duration: Duration::ZERO,
            };
            assert_eq!(src.is_full_range(), full_range);
            assert!(src.try_next_frame().unwrap().is_none() && !src.is_exhausted());
            assert!(src.try_next_frame().unwrap().is_none() && src.is_exhausted());
        }

        // Standalone replay backfills supplied HDR and BT.709-on-BT.2020-matrix colourimetry.
        for yuv in [
            reco_core::render::color::YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                transfer: reco_core::render::color::ColorTransfer::Hlg,
                primaries: reco_core::render::color::ColorPrimaries::Bt2020,
                ..Default::default()
            },
            reco_core::render::color::YuvColor {
                matrix: YuvMatrix::Bt2020Ncl,
                transfer: reco_core::render::color::ColorTransfer::Sdr,
                primaries: reco_core::render::color::ColorPrimaries::Bt709,
                ..Default::default()
            },
        ] {
            let src = PollingSource {
                polls: 0,
                full_range: false,
                stream_sizes: vec![(128, 96); 2],
                color: yuv,
            };
            let mut cfg = StackedEncoderConfig::default();
            configure_replay_color(&mut cfg, &src, src.replay_color_metadata()).unwrap();
            assert_eq!(cfg.inner.color_metadata, ColorMetadata::from_yuv_color(yuv));
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("replay.mkv");
        for sizes in [
            vec![],
            vec![(128, 96)],
            vec![(128, 96); 3],
            vec![(128, 96), (256, 192)],
        ] {
            let src = PollingSource {
                polls: 0,
                full_range: false,
                stream_sizes: sizes,
                color: reco_core::render::color::YuvColor::default(),
            };
            assert!(
                ReplayRecordingSource::wrap(Box::new(src), &path, StackedEncoderConfig::default())
                    .is_err()
            );
            assert!(!path.exists());
        }
    }

    #[test]
    fn replay_recording_source_times_replay_and_forwards_upstream_stats() {
        struct StereoHostSource {
            remaining: usize,
            upstream: UpstreamDecodeStats,
        }
        impl FrameSource for StereoHostSource {
            fn info(&self) -> SourceInfo {
                SourceInfo {
                    layout: reco_core::source::StreamLayout::separate(vec![(64, 36); 2]),
                    fps: 30.0,
                    fps_rational: Some((30, 1)),
                    total_frames: Some(self.remaining as u64),
                }
            }
            fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
                if self.remaining == 0 {
                    return Ok(None);
                }
                self.remaining -= 1;
                let plane = || {
                    std::sync::Arc::new(reco_core::source::Yuv420pData {
                        size: (64, 36),
                        y: vec![120; 64 * 36],
                        u: vec![128; 32 * 18],
                        v: vec![128; 32 * 18],
                    })
                };
                Ok(Some(SourceFrame::untimed(FrameSet::Yuv420p(vec![
                    plane(),
                    plane(),
                ]))))
            }
            fn upstream_stats(&self) -> Option<UpstreamDecodeStats> {
                Some(self.upstream)
            }
        }
        impl ReplaySource for StereoHostSource {}

        let expected = UpstreamDecodeStats {
            frames_decoded: 6,
            decode_ms: 4.5,
            hw_transfer_ms: 0.0,
            convert_ms: 1.2,
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("replay_timing.mkv");
        let cfg = StackedEncoderConfig {
            inner: crate::ffmpeg::encoder::EncoderConfig {
                encoder_name: Some("ffv1".into()),
                container: crate::output::Container::Mkv,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut src = ReplayRecordingSource::wrap(
            Box::new(StereoHostSource {
                remaining: 3,
                upstream: expected,
            }),
            &path,
            cfg,
        )
        .unwrap();
        assert_eq!(src.upstream_stats(), Some(expected));

        // First two frames record replay and report nonzero replay duration (reset after take).
        for _ in 0..2 {
            assert!(src.next_frame().unwrap().is_some());
            assert!(src.take_last_replay_duration() > Duration::ZERO);
            assert_eq!(src.take_last_replay_duration(), Duration::ZERO);
        }
        assert_eq!(src.frames_recorded(), 2);

        // After finish(), subsequent frames pass through unrecorded with zero replay time.
        src.finish().unwrap();
        assert!(src.next_frame().unwrap().is_some());
        assert_eq!(src.take_last_replay_duration(), Duration::ZERO);
        assert_eq!(src.frames_recorded(), 2);
        assert_eq!(src.upstream_stats(), Some(expected));
    }

    #[test]
    fn replay_recording_source_rotates_tiles_and_validates_displayed_dims() {
        struct RotatedStereoHostSource {
            remaining: usize,
            rotations: Vec<i32>,
            y: Vec<u8>,
            u: Vec<u8>,
            v: Vec<u8>,
        }
        impl FrameSource for RotatedStereoHostSource {
            fn info(&self) -> SourceInfo {
                SourceInfo {
                    layout: reco_core::source::StreamLayout::separate(vec![(64, 36); 2]),
                    fps: 30.0,
                    fps_rational: Some((30, 1)),
                    total_frames: Some(self.remaining as u64),
                }
            }
            fn camera_rotations(&self) -> Vec<i32> {
                self.rotations.clone()
            }
            fn next_frame(&mut self) -> Result<Option<SourceFrame>, SourceError> {
                if self.remaining == 0 {
                    return Ok(None);
                }
                self.remaining -= 1;
                let plane = || {
                    std::sync::Arc::new(reco_core::source::Yuv420pData {
                        size: (64, 36),
                        y: self.y.clone(),
                        u: self.u.clone(),
                        v: self.v.clone(),
                    })
                };
                Ok(Some(SourceFrame::untimed(FrameSet::Yuv420p(vec![
                    plane(),
                    plane(),
                ]))))
            }
        }
        impl ReplaySource for RotatedStereoHostSource {}

        // Asymmetric quadrant luma on 64x36: TL=30, TR=90, BL=150, BR=210.
        let mut y = vec![0u8; 64 * 36];
        for row in 0..36 {
            for col in 0..64 {
                y[row * 64 + col] = match (row < 18, col < 32) {
                    (true, true) => 30,
                    (true, false) => 90,
                    (false, true) => 150,
                    (false, false) => 210,
                };
            }
        }
        let u = vec![128u8; 32 * 18];
        let v = vec![128u8; 32 * 18];

        let dir = tempfile::tempdir().unwrap();
        let make_cfg = || StackedEncoderConfig {
            inner: crate::ffmpeg::encoder::EncoderConfig {
                encoder_name: Some("ffv1".into()),
                container: crate::output::Container::Mkv,
                ..Default::default()
            },
            ..Default::default()
        };

        // Mismatched displayed dimensions (90° -> 36x64 vs 0° -> 64x36) must fail preflight.
        let bad = ReplayRecordingSource::wrap(
            Box::new(RotatedStereoHostSource {
                remaining: 1,
                rotations: vec![90, 0],
                y: y.clone(),
                u: u.clone(),
                v: v.clone(),
            }),
            &dir.path().join("bad.mkv"),
            make_cfg(),
        );
        assert!(matches!(
            bad,
            Err(StackedEncodeError::Pack(
                StackError::TileDimensionMismatch { .. }
            ))
        ));

        for (rot, expected_tile, expected_quads) in [
            (90, (36u32, 64u32), [150u8, 30, 210, 90]),
            (180, (64u32, 36u32), [210u8, 150, 90, 30]),
            (270, (36u32, 64u32), [90u8, 210, 30, 150]),
        ] {
            let path = dir.path().join(format!("replay_rot{rot}.mkv"));
            let mut src = ReplayRecordingSource::wrap(
                Box::new(RotatedStereoHostSource {
                    remaining: 1,
                    rotations: vec![rot, rot],
                    y: y.clone(),
                    u: u.clone(),
                    v: v.clone(),
                }),
                &path,
                make_cfg(),
            )
            .unwrap();
            assert!(src.next_frame().unwrap().is_some());
            src.finish().unwrap();

            let mut dec = crate::ffmpeg::decoder::VideoDecoder::open(&path).unwrap();
            let (_, decoded) = dec.next_raw_yuv420p().unwrap().unwrap();
            let (tw, th) = expected_tile;
            assert_eq!(decoded.size, (tw, th * 2));
            let w = tw as usize;
            let h = th as usize;
            for tile in 0..2 {
                let y0 = tile * h;
                let sample = |row: usize, col: usize| decoded.y[(y0 + row) * w + col];
                let got = [
                    sample(h / 4, w / 4),
                    sample(h / 4, 3 * w / 4),
                    sample(3 * h / 4, w / 4),
                    sample(3 * h / 4, 3 * w / 4),
                ];
                assert_eq!(got, expected_quads, "replay tile {tile} mismatch at {rot}°");
            }
        }

        // Malformed truncated plane at 90° must disable replay cleanly without panicking.
        let bad_plane_path = dir.path().join("replay_malformed_rot90.mkv");
        let mut malformed = ReplayRecordingSource::wrap(
            Box::new(RotatedStereoHostSource {
                remaining: 1,
                rotations: vec![90, 90],
                y: vec![120; 10], // truncated vs 64*36
                u: u.clone(),
                v: v.clone(),
            }),
            &bad_plane_path,
            make_cfg(),
        )
        .unwrap();
        assert!(malformed.next_frame().unwrap().is_some());
        assert_eq!(malformed.frames_recorded(), 0);
        malformed.finish().unwrap();
    }
}
