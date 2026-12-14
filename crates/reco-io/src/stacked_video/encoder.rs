//! Encode packed camera planes for replay without rendered-output colour conversion.

use super::{GridLayout, StackError, pack_yuv420p};
use crate::ffmpeg::encoder::{EncodeError, EncoderConfig, PreparedVideoEncoder, VideoEncoder};
use crate::output::{BitDepth, Codec, Container, Quality, QualityPreset};
use reco_core::source::Yuv420pFrame;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Errors from stacked-video encoding (flattens pack and FFmpeg layers).
#[derive(Debug, Error)]
pub enum StackedEncodeError {
    /// Pack-layer error (tile dimensions, count, etc.).
    #[error("pack: {0}")]
    Pack(#[from] StackError),
    /// FFmpeg-layer error (codec open, mux, write).
    #[error("encode: {0}")]
    Encode(#[from] EncodeError),
}

/// Configuration for [`StackedEncoder`]: Matroska + H.264 + 30-frame GOP by default.
#[derive(Debug, Clone)]
pub struct StackedEncoderConfig {
    /// Inner FFmpeg encoder config.
    pub inner: EncoderConfig,
    /// Output frames-per-second `(num, den)` (`None` falls back to 30fps on bare open).
    pub fps: Option<(i32, i32)>,
    /// Range of the supplied camera planes.
    pub full_range: bool,
}

impl Default for StackedEncoderConfig {
    fn default() -> Self {
        Self {
            inner: EncoderConfig {
                container: Container::Mkv,
                codec: Some(Codec::H264),
                bit_depth: BitDepth::Eight,
                quality: Quality::Preset(QualityPreset::Fast),
                encoder_name: None,
                preset: None,
                audio_source: None,
                gop_size: Some(30),
                low_latency: true,
                stream_url: None,
                ..Default::default()
            },
            fps: None,
            full_range: false,
        }
    }
}

/// Stacked-video encoder (one instance per output file).
pub struct StackedEncoder {
    layout: GridLayout,
    encoder: VideoEncoder,
}

/// Validated stacked-video codec state opened without creating the replay output file.
pub struct PreparedStackedEncoder {
    layout: GridLayout,
    output_path: PathBuf,
    config: StackedEncoderConfig,
    prepared: PreparedVideoEncoder,
}

impl PreparedStackedEncoder {
    /// Open the replay container and muxer for this prepared encoder.
    pub fn open(self) -> Result<StackedEncoder, StackedEncodeError> {
        let encoder = self.prepared.open(&self.output_path, &self.config.inner)?;
        log::info!(
            "StackedEncoder: {}x{} ({}x{} grid) -> {} ({})",
            self.layout.packed_width(),
            self.layout.packed_height(),
            self.layout.rows(),
            self.layout.cols(),
            self.output_path.display(),
            encoder.encoder_name(),
        );
        Ok(StackedEncoder {
            layout: self.layout,
            encoder,
        })
    }
}

impl StackedEncoder {
    /// Open a new stacked-video file for `layout`.
    pub fn new(
        layout: GridLayout,
        output_path: &Path,
        config: StackedEncoderConfig,
    ) -> Result<Self, StackedEncodeError> {
        Self::prepare(layout, output_path, config, false, false)?.open()
    }

    pub(crate) fn prepare(
        layout: GridLayout,
        output_path: &Path,
        config: StackedEncoderConfig,
        is_gpu_pack: bool,
        scale_requested: bool,
    ) -> Result<PreparedStackedEncoder, StackedEncodeError> {
        if config.inner.bit_depth == BitDepth::Ten {
            return Err(EncodeError::InvalidConfig(
                "stacked video requires 8-bit YUV420P input".into(),
            )
            .into());
        }
        let (n, d) = config.fps.unwrap_or_else(|| {
            log::warn!("StackedEncoder opened without fps; defaulting to 30fps");
            (30, 1)
        });
        let prepared = VideoEncoder::prepare_source(
            output_path,
            layout.packed_width(),
            layout.packed_height(),
            ffmpeg_next::Rational(n, d),
            &config.inner,
            config.full_range,
        )
        .map_err(|e| e.with_replay_hint(is_gpu_pack, scale_requested))?;
        Ok(PreparedStackedEncoder {
            layout,
            output_path: output_path.to_path_buf(),
            config,
            prepared,
        })
    }

    /// Pack and write one row-major tuple of optional tiles.
    pub fn push(&mut self, tiles: &[Option<&Yuv420pFrame>]) -> Result<(), StackedEncodeError> {
        let packed = pack_yuv420p(&self.layout, tiles)?;
        self.encoder
            .write_yuv420p_planes(&packed.y, &packed.u, &packed.v, None)?;
        Ok(())
    }

    /// Pack and write a slice of populated tiles.
    pub fn push_all(&mut self, tiles: &[&Yuv420pFrame]) -> Result<(), StackedEncodeError> {
        let opts: Vec<_> = tiles.iter().copied().map(Some).collect();
        self.push(&opts)
    }

    /// Flush encoded packets and container buffers for concurrent replay readers.
    pub fn flush(&mut self) -> Result<(), StackedEncodeError> {
        self.encoder.flush_to_disk()?;
        Ok(())
    }

    /// Write pre-packed YUV420P atlas bytes directly (GPU-pack path).
    pub fn push_prepacked_yuv420p(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> Result<(), StackedEncodeError> {
        self.encoder.write_yuv420p_planes(y, u, v, None)?;
        Ok(())
    }

    /// Finalize the output container.
    pub fn finish(&mut self) -> Result<(), StackedEncodeError> {
        self.encoder.finish()?;
        Ok(())
    }

    /// Configured grid layout.
    pub fn layout(&self) -> &GridLayout {
        &self.layout
    }
}
