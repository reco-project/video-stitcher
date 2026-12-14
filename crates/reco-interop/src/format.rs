//! Shared video pixel-format and YCbCr color metadata types.
//!
//! These pure-Rust POD types are available both with and without the `gpu`
//! feature so CPU-only consumers (`reco-core --no-default-features`,
//! `reco-io --no-default-features`) can describe video color spaces and native
//! frame layouts without pulling in `wgpu` or OS FFI crates.

/// Supported YCbCr matrix coefficients (ITU-T H.273).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum YuvMatrix {
    /// BT.709.
    #[default]
    Bt709 = 0,
    /// BT.2020 non-constant luminance.
    Bt2020Ncl = 1,
    /// Conventional BT.601 (SMPTE 170M or BT.470BG).
    Bt601 = 2,
}

/// Storage of the normalized YCbCr samples supplied to the renderer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum YuvSampleFormat {
    /// 8-bit samples normalized by 255.
    #[default]
    Unorm8,
    /// 10-bit samples in the upper bits of a 16-bit UNORM plane.
    P010,
}

/// Transfer characteristics (ITU-T H.273) relevant to SDR/HDR rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorTransfer {
    /// Standard dynamic range (BT.709 / sRGB / unspecified).
    #[default]
    Sdr = 0,
    /// Perceptual Quantizer (SMPTE ST 2084 / HDR10).
    Pq = 1,
    /// Hybrid Log-Gamma (ARIB STD-B67).
    Hlg = 2,
}

/// Colour primaries (ITU-T H.273) relevant to SDR/HDR gamut mapping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorPrimaries {
    /// BT.709 / sRGB (or unspecified SDR).
    #[default]
    Bt709 = 0,
    /// BT.2020 / BT.2100 wide colour gamut.
    Bt2020 = 1,
}

/// Matrix, range, sample storage, and colourimetry of a YCbCr image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct YuvColor {
    /// Matrix relating nonlinear RGB to YCbCr.
    pub matrix: YuvMatrix,
    /// Use the full code range, with chroma centered at 128 (8-bit) or 512 (10-bit).
    pub full_range: bool,
    /// Sample storage and normalization.
    pub samples: YuvSampleFormat,
    /// Transfer function (`Sdr`, `Pq`, or `Hlg`).
    pub transfer: ColorTransfer,
    /// Colour primaries (`Bt709` or `Bt2020`).
    pub primaries: ColorPrimaries,
}

impl YuvColor {
    /// Rendered delivery uses 8-bit limited-range samples in the target matrix.
    pub const fn delivery(matrix: YuvMatrix) -> Self {
        Self {
            matrix,
            full_range: false,
            samples: YuvSampleFormat::Unorm8,
            transfer: ColorTransfer::Sdr,
            primaries: ColorPrimaries::Bt709,
        }
    }

    /// Whether this image carries an HDR transfer function or BT.2020 colourimetry.
    pub const fn is_hdr(self) -> bool {
        !matches!(self.transfer, ColorTransfer::Sdr)
            || matches!(self.primaries, ColorPrimaries::Bt2020)
    }
}

/// GPU-side pixel format for NV12-family zero-copy decode output.
///
/// Determines texture formats and byte widths for CUDA/Vulkan, Metal, and
/// D3D11 shared texture creation. The shader works unchanged for all variants
/// because wgpu's Unorm normalization maps both 8-bit `[0, 255]` and 16-bit
/// `[0, 65535]` values to `[0.0, 1.0]` in the fragment shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GpuPixelFormat {
    /// 8-bit NV12 (standard H.264/HEVC decode output).
    /// Y plane: `R8Unorm`, UV plane: `Rg8Unorm`, 1 byte per sample.
    Nv12,
    /// 10-bit P010 (e.g. DJI Action 4 HEVC 10-bit).
    /// Y plane: `R16Unorm`, UV plane: `Rg16Unorm`, 2 bytes per sample.
    /// NVDEC stores 10-bit values in the upper bits of each `u16`.
    P010,
}

impl GpuPixelFormat {
    /// wgpu texture format for the Y (luma) plane.
    #[cfg(feature = "gpu")]
    pub fn y_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Nv12 => wgpu::TextureFormat::R8Unorm,
            Self::P010 => wgpu::TextureFormat::R16Unorm,
        }
    }

    /// wgpu texture format for the UV (chroma) plane.
    #[cfg(feature = "gpu")]
    pub fn uv_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Nv12 => wgpu::TextureFormat::Rg8Unorm,
            Self::P010 => wgpu::TextureFormat::Rg16Unorm,
        }
    }

    /// Bytes per luma/chroma sample (1 for 8-bit, 2 for 10-bit).
    pub fn bytes_per_sample(self) -> usize {
        match self {
            Self::Nv12 => 1,
            Self::P010 => 2,
        }
    }

    /// YCbCr sample storage format corresponding to this pixel layout.
    pub const fn sample_format(self) -> YuvSampleFormat {
        match self {
            Self::Nv12 => YuvSampleFormat::Unorm8,
            Self::P010 => YuvSampleFormat::P010,
        }
    }

    /// wgpu texture format for the full NV12/P010 texture (used for D3D11 import).
    #[cfg(feature = "gpu")]
    pub fn wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Nv12 => wgpu::TextureFormat::NV12,
            Self::P010 => wgpu::TextureFormat::P010,
        }
    }
}
