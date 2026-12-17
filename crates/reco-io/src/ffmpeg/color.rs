//! Stream colourimetry metadata (VUI / container colour description).

use ffmpeg_next as ffmpeg;
use reco_core::render::color::{ColorPrimaries, ColorTransfer, YuvMatrix};
use std::ffi::c_int;
use std::fmt;
use std::ptr;

#[derive(Clone, Copy, PartialEq, Eq)]
struct SideDataBuf<const N: usize> {
    bytes: [u8; N],
    len: u8,
}

impl<const N: usize> SideDataBuf<N> {
    fn from_slice(src: &[u8]) -> Option<Self> {
        if src.is_empty() || src.len() > N || src.len() > usize::from(u8::MAX) {
            return None;
        }
        let mut bytes = [0u8; N];
        bytes[..src.len()].copy_from_slice(src);
        Some(Self {
            bytes,
            len: src.len() as u8,
        })
    }

    fn as_slice(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }
}

impl<const N: usize> fmt::Debug for SideDataBuf<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SideDataBuf")
            .field("len", &self.len)
            .finish()
    }
}

/// Static HDR side-data payloads carried alongside [`ColorMetadata`].
///
/// Stores opaque FFmpeg POD payloads (`AVMasteringDisplayMetadata`, `AVContentLightMetadata`,
/// `AVAmbientViewingEnvironment`) captured from the current process's FFmpeg demuxer or decoder
/// so compatible HDR passthrough exports preserve container boxes (`mdcv`, `clli`, and `amve`
/// on FFmpeg 7+) and encoder SEI metadata without ABI struct duplication.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HdrStaticMetadata {
    mastering_display: Option<SideDataBuf<128>>,
    content_light: Option<SideDataBuf<32>>,
    ambient_viewing: Option<SideDataBuf<64>>,
}

impl HdrStaticMetadata {
    /// Empty static HDR side-data set (const-compatible for static metadata definitions).
    pub const fn empty() -> Self {
        Self {
            mastering_display: None,
            content_light: None,
            ambient_viewing: None,
        }
    }

    /// Returns `true` when no static HDR side-data payloads are present.
    pub const fn is_empty(self) -> bool {
        self.mastering_display.is_none()
            && self.content_light.is_none()
            && self.ambient_viewing.is_none()
    }

    /// Returns `true` when SMPTE ST 2086 mastering display metadata (`mdcv`) is present.
    pub const fn has_mastering_display(self) -> bool {
        self.mastering_display.is_some()
    }

    /// Returns `true` when CTA-861.3 content light level metadata (`clli`) is present.
    pub const fn has_content_light(self) -> bool {
        self.content_light.is_some()
    }

    /// Returns `true` when ambient viewing environment metadata (`amve`) is present.
    pub const fn has_ambient_viewing(self) -> bool {
        self.ambient_viewing.is_some()
    }

    /// Drop content light level statistics (`MaxCLL`/`MaxFALL`) when pixel grading or
    /// exposure matching invalidates the source peak/average luminance measurements.
    pub const fn without_content_light(mut self) -> Self {
        self.content_light = None;
        self
    }

    #[cfg(test)]
    pub(crate) fn test_populated() -> Self {
        Self {
            mastering_display: SideDataBuf::from_slice(&[1u8; 88]),
            content_light: SideDataBuf::from_slice(&[2u8; 8]),
            ambient_viewing: SideDataBuf::from_slice(&[3u8; 24]),
        }
    }

    pub(crate) fn or(self, fallback: Self) -> Self {
        Self {
            mastering_display: self.mastering_display.or(fallback.mastering_display),
            content_light: self.content_light.or(fallback.content_light),
            ambient_viewing: self.ambient_viewing.or(fallback.ambient_viewing),
        }
    }

    pub(crate) fn reconcile(cameras: &[ColorMetadata]) -> Self {
        fn merge_slot<const N: usize>(
            iter: impl Iterator<Item = Option<SideDataBuf<N>>>,
        ) -> Option<SideDataBuf<N>> {
            let mut resolved: Option<SideDataBuf<N>> = None;
            for val in iter.flatten() {
                match resolved {
                    None => resolved = Some(val),
                    Some(existing) if existing == val => {}
                    Some(_) => return None,
                }
            }
            resolved
        }

        Self {
            mastering_display: merge_slot(cameras.iter().map(|c| c.hdr_static.mastering_display)),
            content_light: merge_slot(cameras.iter().map(|c| c.hdr_static.content_light)),
            ambient_viewing: merge_slot(cameras.iter().map(|c| c.hdr_static.ambient_viewing)),
        }
    }

    /// Extract static HDR side data from an FFmpeg stream's codec parameters or legacy stream side data.
    pub(crate) fn from_stream(stream: &ffmpeg::Stream<'_>) -> Self {
        use ffmpeg::ffi::{self, AVPacketSideDataType};

        let parameters = stream.parameters();
        // SAFETY: `parameters` owns a live `AVCodecParameters` for `stream`.
        let (coded_sd, nb_coded_sd) = unsafe {
            let raw = &*parameters.as_ptr();
            (raw.coded_side_data, raw.nb_coded_side_data)
        };

        let read_coded = |kind: AVPacketSideDataType| -> Option<&[u8]> {
            // SAFETY: `(coded_sd, nb_coded_sd)` are read directly from live `AVCodecParameters`.
            let entry = unsafe { ffi::av_packet_side_data_get(coded_sd, nb_coded_sd, kind) };
            if entry.is_null() {
                return None;
            }
            // SAFETY: non-null entry points to a valid FFmpeg side-data descriptor.
            unsafe {
                let data = (*entry).data;
                let size = (*entry).size;
                (!data.is_null() && size > 0).then(|| std::slice::from_raw_parts(data, size))
            }
        };

        let mut mastering_display =
            read_coded(AVPacketSideDataType::AV_PKT_DATA_MASTERING_DISPLAY_METADATA)
                .and_then(SideDataBuf::from_slice);
        let mut content_light = read_coded(AVPacketSideDataType::AV_PKT_DATA_CONTENT_LIGHT_LEVEL)
            .and_then(SideDataBuf::from_slice);
        #[cfg(ffmpeg_7_0)]
        let mut ambient_viewing =
            read_coded(AVPacketSideDataType::AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT)
                .and_then(SideDataBuf::from_slice);
        #[cfg(not(ffmpeg_7_0))]
        let ambient_viewing = None;

        for sd in stream.side_data() {
            match sd.kind() {
                ffmpeg::codec::packet::side_data::Type::MasteringDisplayMetadata
                    if mastering_display.is_none() =>
                {
                    mastering_display = SideDataBuf::from_slice(sd.data());
                }
                ffmpeg::codec::packet::side_data::Type::ContentLightLevel
                    if content_light.is_none() =>
                {
                    content_light = SideDataBuf::from_slice(sd.data());
                }
                #[cfg(ffmpeg_7_0)]
                ffmpeg::codec::packet::side_data::Type::AMBIENT_VIEWING_ENVIRONMENT
                    if ambient_viewing.is_none() =>
                {
                    ambient_viewing = SideDataBuf::from_slice(sd.data());
                }
                _ => {}
            }
        }

        Self {
            mastering_display,
            content_light,
            ambient_viewing,
        }
    }

    /// Extract static HDR side data from a decoded video frame (e.g. in-band HEVC SEI).
    pub(crate) fn from_frame(frame: &ffmpeg::frame::Video) -> Self {
        use ffmpeg::ffi::{self, AVFrameSideDataType};

        let read_frame = |kind: AVFrameSideDataType| -> Option<&[u8]> {
            // SAFETY: `frame` borrows a live `AVFrame`.
            let entry = unsafe { ffi::av_frame_get_side_data(frame.as_ptr(), kind) };
            if entry.is_null() {
                return None;
            }
            // SAFETY: non-null entry points to a valid `AVFrameSideData` owned by `frame`.
            unsafe {
                let data = (*entry).data;
                let size = (*entry).size;
                (!data.is_null() && size > 0).then(|| std::slice::from_raw_parts(data, size))
            }
        };

        Self {
            mastering_display: read_frame(
                AVFrameSideDataType::AV_FRAME_DATA_MASTERING_DISPLAY_METADATA,
            )
            .and_then(SideDataBuf::from_slice),
            content_light: read_frame(AVFrameSideDataType::AV_FRAME_DATA_CONTENT_LIGHT_LEVEL)
                .and_then(SideDataBuf::from_slice),
            ambient_viewing: read_frame(
                AVFrameSideDataType::AV_FRAME_DATA_AMBIENT_VIEWING_ENVIRONMENT,
            )
            .and_then(SideDataBuf::from_slice),
        }
    }

    unsafe fn attach_packet_side_data(
        psd: *mut *mut ffmpeg::ffi::AVPacketSideData,
        pnb: *mut c_int,
        kind: ffmpeg::ffi::AVPacketSideDataType,
        bytes: &[u8],
    ) {
        if bytes.is_empty() {
            return;
        }
        // SAFETY: caller guarantees `psd` and `pnb` belong to a live FFmpeg parameter/codec struct.
        unsafe {
            if !ffmpeg::ffi::av_packet_side_data_get(*psd, *pnb, kind).is_null() {
                return;
            }
            let entry = ffmpeg::ffi::av_packet_side_data_new(psd, pnb, kind, bytes.len(), 0);
            if !entry.is_null() && !(*entry).data.is_null() {
                ptr::copy_nonoverlapping(bytes.as_ptr(), (*entry).data, bytes.len());
            }
        }
    }

    /// Attach static HDR side data onto an unopened FFmpeg 7+ video encoder context
    /// (`AVCodecContext.decoded_side_data`) so encoders such as `libx265` emit in-band SEI.
    #[cfg(ffmpeg_7_0)]
    pub(crate) fn apply_to_encoder_context(self, enc: &mut ffmpeg::encoder::video::Video) {
        use ffmpeg::ffi::{self, AVFrameSideDataType};

        if self.is_empty() {
            return;
        }
        // SAFETY: `enc` owns a live, unopened `AVCodecContext`.
        unsafe {
            let ctx = enc.as_mut_ptr();
            let attach = |kind: AVFrameSideDataType, bytes: &[u8]| {
                if bytes.is_empty() {
                    return;
                }
                let entry = ffi::av_frame_side_data_new(
                    &mut (*ctx).decoded_side_data,
                    &mut (*ctx).nb_decoded_side_data,
                    kind,
                    bytes.len(),
                    0,
                );
                if !entry.is_null() && !(*entry).data.is_null() {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), (*entry).data, bytes.len());
                }
            };
            if let Some(mdcv) = self.mastering_display {
                attach(
                    AVFrameSideDataType::AV_FRAME_DATA_MASTERING_DISPLAY_METADATA,
                    mdcv.as_slice(),
                );
            }
            if let Some(clli) = self.content_light {
                attach(
                    AVFrameSideDataType::AV_FRAME_DATA_CONTENT_LIGHT_LEVEL,
                    clli.as_slice(),
                );
            }
            if let Some(amve) = self.ambient_viewing {
                attach(
                    AVFrameSideDataType::AV_FRAME_DATA_AMBIENT_VIEWING_ENVIRONMENT,
                    amve.as_slice(),
                );
            }
        }
    }

    #[cfg(not(ffmpeg_7_0))]
    pub(crate) fn apply_to_encoder_context(self, _enc: &mut ffmpeg::encoder::video::Video) {}

    /// Attach static HDR side data onto a reusable encoder input `AVFrame` so encoders that read
    /// per-frame side data (e.g. hardware HEVC encoders) receive it with zero per-frame allocation.
    pub(crate) fn apply_to_frame(self, frame: &mut ffmpeg::frame::Video) {
        use ffmpeg::ffi::{self, AVFrameSideDataType};

        if self.is_empty() {
            return;
        }
        // SAFETY: `frame` uniquely owns a live `AVFrame`.
        unsafe {
            let mut attach = |kind: AVFrameSideDataType, bytes: &[u8]| {
                if bytes.is_empty() || !ffi::av_frame_get_side_data(frame.as_ptr(), kind).is_null()
                {
                    return;
                }
                let entry = ffi::av_frame_new_side_data(frame.as_mut_ptr(), kind, bytes.len());
                if !entry.is_null() && !(*entry).data.is_null() {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), (*entry).data, bytes.len());
                }
            };
            if let Some(mdcv) = self.mastering_display {
                attach(
                    AVFrameSideDataType::AV_FRAME_DATA_MASTERING_DISPLAY_METADATA,
                    mdcv.as_slice(),
                );
            }
            if let Some(clli) = self.content_light {
                attach(
                    AVFrameSideDataType::AV_FRAME_DATA_CONTENT_LIGHT_LEVEL,
                    clli.as_slice(),
                );
            }
            if let Some(amve) = self.ambient_viewing {
                attach(
                    AVFrameSideDataType::AV_FRAME_DATA_AMBIENT_VIEWING_ENVIRONMENT,
                    amve.as_slice(),
                );
            }
        }
    }

    /// Attach static HDR side data onto output stream codec parameters so container muxers
    /// (MP4, MOV, MKV) write `mdcv`, `clli`, and (on FFmpeg 7+) `amve` atoms.
    pub(crate) fn apply_to_codec_parameters(self, params: &mut ffmpeg::codec::Parameters) {
        use ffmpeg::ffi::AVPacketSideDataType;

        if self.is_empty() {
            return;
        }
        // SAFETY: `params` uniquely owns a live `AVCodecParameters`.
        unsafe {
            let par = params.as_mut_ptr();
            if let Some(mdcv) = self.mastering_display {
                Self::attach_packet_side_data(
                    &mut (*par).coded_side_data,
                    &mut (*par).nb_coded_side_data,
                    AVPacketSideDataType::AV_PKT_DATA_MASTERING_DISPLAY_METADATA,
                    mdcv.as_slice(),
                );
            }
            if let Some(clli) = self.content_light {
                Self::attach_packet_side_data(
                    &mut (*par).coded_side_data,
                    &mut (*par).nb_coded_side_data,
                    AVPacketSideDataType::AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
                    clli.as_slice(),
                );
            }
            #[cfg(ffmpeg_7_0)]
            if let Some(amve) = self.ambient_viewing {
                Self::attach_packet_side_data(
                    &mut (*par).coded_side_data,
                    &mut (*par).nb_coded_side_data,
                    AVPacketSideDataType::AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT,
                    amve.as_slice(),
                );
            }
        }
    }
}

pub(crate) fn swscale_matrix(matrix: YuvMatrix) -> i32 {
    use ffmpeg::ffi::*;
    match matrix {
        YuvMatrix::Bt709 => SWS_CS_ITU709,
        YuvMatrix::Bt2020Ncl => SWS_CS_BT2020,
        YuvMatrix::Bt601 => SWS_CS_SMPTE170M,
    }
}

/// ITU-T H.273 colourimetry metadata carried by video streams and containers.
///
/// Each field is `None` when unspecified, reserved, or otherwise absent.
/// Range (`full` vs `limited`) is tracked separately because the renderer
/// emits 8-bit limited-range YUV in the resolved source matrix.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ColorMetadata {
    /// Colour primaries (e.g. `BT2020`, `BT709`).
    pub primaries: Option<ffmpeg::color::Primaries>,
    /// Transfer characteristics (e.g. `ARIB_STD_B67` for HLG, `SMPTE2084` for PQ).
    pub transfer: Option<ffmpeg::color::TransferCharacteristic>,
    /// Matrix coefficients / YUV colour space (e.g. `BT2020NCL`, `BT709`).
    pub space: Option<ffmpeg::color::Space>,
    /// Static HDR side data (`mdcv`, `clli`, `amve`) carried on HDR passthrough exports.
    pub hdr_static: HdrStaticMetadata,
}

impl ColorMetadata {
    /// Standard SDR BT.709 colourimetry metadata (primaries, transfer, and matrix).
    pub const fn sdr_bt709() -> Self {
        Self {
            primaries: Some(ffmpeg::color::Primaries::BT709),
            transfer: Some(ffmpeg::color::TransferCharacteristic::BT709),
            space: Some(ffmpeg::color::Space::BT709),
            hdr_static: HdrStaticMetadata {
                mastering_display: None,
                content_light: None,
                ambient_viewing: None,
            },
        }
    }

    /// Derive FFmpeg VUI colourimetry tags from a renderer [`reco_core::render::color::YuvColor`].
    pub const fn from_yuv_color(color: reco_core::render::color::YuvColor) -> Self {
        Self {
            primaries: Some(match color.primaries {
                ColorPrimaries::Bt2020 => ffmpeg::color::Primaries::BT2020,
                ColorPrimaries::Bt709 => ffmpeg::color::Primaries::BT709,
            }),
            transfer: Some(match color.transfer {
                ColorTransfer::Pq => ffmpeg::color::TransferCharacteristic::SMPTE2084,
                ColorTransfer::Hlg => ffmpeg::color::TransferCharacteristic::ARIB_STD_B67,
                ColorTransfer::Sdr => ffmpeg::color::TransferCharacteristic::BT709,
            }),
            space: Some(match color.matrix {
                YuvMatrix::Bt2020Ncl => ffmpeg::color::Space::BT2020NCL,
                YuvMatrix::Bt709 => ffmpeg::color::Space::BT709,
                YuvMatrix::Bt601 => ffmpeg::color::Space::SMPTE170M,
            }),
            hdr_static: HdrStaticMetadata {
                mastering_display: None,
                content_light: None,
                ambient_viewing: None,
            },
        }
    }

    /// Backfill empty metadata from a renderer [`reco_core::render::color::YuvColor`] when
    /// needed to preserve HDR transfer/primaries or explicit BT.709 primaries on a BT.2020 NCL
    /// matrix (so reopening does not infer BT.2020 HDR from matrix alone).
    pub(crate) fn fallback_from_yuv_color(self, color: reco_core::render::color::YuvColor) -> Self {
        if self.is_empty() && (color.is_hdr() || color.matrix == YuvMatrix::Bt2020Ncl) {
            Self::from_yuv_color(color)
        } else {
            self
        }
    }

    /// Classify source transfer characteristics for renderer colour-space handling.
    pub fn transfer_kind(self) -> ColorTransfer {
        match self.normalized().transfer {
            Some(ffmpeg::color::TransferCharacteristic::SMPTE2084) => ColorTransfer::Pq,
            Some(ffmpeg::color::TransferCharacteristic::ARIB_STD_B67) => ColorTransfer::Hlg,
            _ => ColorTransfer::Sdr,
        }
    }

    fn effective_primaries(self) -> ffmpeg::color::Primaries {
        self.primaries.unwrap_or(match self.space {
            Some(ffmpeg::color::Space::BT2020NCL | ffmpeg::color::Space::BT2020CL) => {
                ffmpeg::color::Primaries::BT2020
            }
            _ => ffmpeg::color::Primaries::BT709,
        })
    }

    /// Classify source colour primaries for renderer gamut handling.
    pub fn primaries_kind(self) -> ColorPrimaries {
        match self.normalized().effective_primaries() {
            ffmpeg::color::Primaries::BT2020 => ColorPrimaries::Bt2020,
            _ => ColorPrimaries::Bt709,
        }
    }

    /// Construct normalized metadata including static HDR side data from an FFmpeg stream.
    pub(crate) fn from_stream(stream: &ffmpeg::Stream<'_>) -> Self {
        let parameters = stream.parameters();
        // SAFETY: `parameters` owns a live `AVCodecParameters` for this video stream.
        let raw = unsafe { &*parameters.as_ptr() };
        Self {
            primaries: Some(ffmpeg::color::Primaries::from(raw.color_primaries)),
            transfer: Some(ffmpeg::color::TransferCharacteristic::from(raw.color_trc)),
            space: Some(ffmpeg::color::Space::from(raw.color_space)),
            hdr_static: HdrStaticMetadata::from_stream(stream),
        }
        .normalized()
    }

    /// Construct normalized metadata from a decoded FFmpeg video frame.
    pub(crate) fn from_frame(frame: &ffmpeg::frame::Video) -> Self {
        Self {
            primaries: Some(frame.color_primaries()),
            transfer: Some(frame.color_transfer_characteristic()),
            space: Some(frame.color_space()),
            hdr_static: HdrStaticMetadata::from_frame(frame),
        }
        .normalized()
    }

    /// Drop unspecified, reserved, or non-YUV values so only valid VUI tags remain.
    /// Static HDR side data is also stripped unless the normalized stream is HDR/wide-gamut.
    pub fn normalized(self) -> Self {
        let primaries = self.primaries.filter(|p| {
            !matches!(
                p,
                ffmpeg::color::Primaries::Unspecified
                    | ffmpeg::color::Primaries::Reserved
                    | ffmpeg::color::Primaries::Reserved0
            )
        });
        let transfer = self.transfer.filter(|t| {
            !matches!(
                t,
                ffmpeg::color::TransferCharacteristic::Unspecified
                    | ffmpeg::color::TransferCharacteristic::Reserved
                    | ffmpeg::color::TransferCharacteristic::Reserved0
            )
        });
        let space = self.space.filter(|s| {
            !matches!(
                s,
                ffmpeg::color::Space::Unspecified
                    | ffmpeg::color::Space::Reserved
                    | ffmpeg::color::Space::RGB
            )
        });
        let is_hdr = matches!(
            transfer,
            Some(
                ffmpeg::color::TransferCharacteristic::SMPTE2084
                    | ffmpeg::color::TransferCharacteristic::ARIB_STD_B67
            )
        ) || primaries == Some(ffmpeg::color::Primaries::BT2020)
            || (primaries.is_none()
                && matches!(
                    space,
                    Some(ffmpeg::color::Space::BT2020NCL | ffmpeg::color::Space::BT2020CL)
                ));
        Self {
            primaries,
            transfer,
            space,
            hdr_static: if is_hdr {
                self.hdr_static
            } else {
                HdrStaticMetadata::default()
            },
        }
    }

    /// Return a copy containing only normalized VUI colourimetry tags (no static HDR side data).
    pub(crate) fn vui_only(self) -> Self {
        let mut n = self.normalized();
        n.hdr_static = HdrStaticMetadata::empty();
        n
    }

    /// Returns `true` when probing the first decoded frame for in-band HDR SEI can backfill
    /// missing static metadata (`mdcv`/`clli` for PQ, `amve` for HLG).
    pub(crate) fn needs_hdr_sei_probe(self) -> bool {
        match self.transfer_kind() {
            ColorTransfer::Pq => {
                !self.hdr_static.has_mastering_display() || !self.hdr_static.has_content_light()
            }
            ColorTransfer::Hlg => !self.hdr_static.has_ambient_viewing(),
            ColorTransfer::Sdr => false,
        }
    }

    /// Returns `true` when no colourimetry fields are specified.
    pub fn is_empty(self) -> bool {
        let normalized = self.normalized();
        normalized.primaries.is_none()
            && normalized.transfer.is_none()
            && normalized.space.is_none()
    }

    /// Returns `true` when the metadata signals an HDR transfer function or BT.2020 primaries.
    ///
    /// Matches [`reco_core::render::color::YuvColor::is_hdr`] so colourimetry decisions stay
    /// consistent between metadata checks and the renderer.
    pub fn is_hdr(self) -> bool {
        self.transfer_kind() != ColorTransfer::Sdr
            || self.primaries_kind() == ColorPrimaries::Bt2020
    }

    /// Fill any unspecified fields in `self` from `fallback`, preserving explicit fields.
    pub(crate) fn or(self, fallback: Self) -> Self {
        let primary = self.normalized();
        let fallback = fallback.normalized();
        Self {
            primaries: primary.primaries.or(fallback.primaries),
            transfer: primary.transfer.or(fallback.transfer),
            space: primary.space.or(fallback.space),
            hdr_static: primary.hdr_static.or(fallback.hdr_static),
        }
        .normalized()
    }

    /// Resolve the YCbCr matrix of decoded input. Missing matrix tags
    /// default to BT.2020 NCL for BT.2020 primaries and to BT.709 for SDR.
    pub(crate) fn matrix(self) -> Result<YuvMatrix, String> {
        use ffmpeg::color::{Primaries, Space};

        let source = self.normalized();
        match source.space {
            Some(Space::BT709) => Ok(YuvMatrix::Bt709),
            Some(Space::BT2020NCL) => Ok(YuvMatrix::Bt2020Ncl),
            Some(Space::SMPTE170M | Space::BT470BG) => Ok(YuvMatrix::Bt601),
            Some(space) => Err(format!("unsupported YCbCr matrix {space:?}")),
            None if source.primaries == Some(Primaries::BT2020) => Ok(YuvMatrix::Bt2020Ncl),
            None if source.is_hdr() => {
                Err("HDR input requires a YCbCr matrix tag or BT.2020 primaries".into())
            }
            None => Ok(YuvMatrix::Bt709),
        }
    }

    /// Tag the matrix actually used for encoded YCbCr, retaining the BT.601 alias
    /// from the source when applicable.
    pub(crate) fn with_matrix(self, matrix: YuvMatrix) -> Self {
        use ffmpeg::color::Space;

        let mut metadata = self.normalized();
        metadata.space = Some(match matrix {
            YuvMatrix::Bt709 => Space::BT709,
            YuvMatrix::Bt2020Ncl => Space::BT2020NCL,
            YuvMatrix::Bt601 if metadata.space == Some(Space::BT470BG) => Space::BT470BG,
            YuvMatrix::Bt601 => Space::SMPTE170M,
        });
        metadata
    }

    /// Compare effective tags, including the defaults for untagged SDR and inferred BT.2020 primaries.
    pub(crate) fn matches_description(self, other: Self) -> Result<bool, String> {
        use ffmpeg::color::TransferCharacteristic;

        let left = self.normalized();
        let right = other.normalized();
        Ok(left.matrix()? == right.matrix()?
            && left.effective_primaries() == right.effective_primaries()
            && left.transfer.unwrap_or(TransferCharacteristic::BT709)
                == right.transfer.unwrap_or(TransferCharacteristic::BT709))
    }

    /// Resolve a shared colour description for compositing.
    pub(crate) fn reconcile(cameras: &[Self]) -> Result<(Self, YuvMatrix), String> {
        let Some((&first, rest)) = cameras.split_first() else {
            return Ok((Self::default(), YuvMatrix::Bt709));
        };
        let first = first.normalized();
        let matrix = first.matrix()?;
        let mut shared = first;
        for (index, &other) in rest.iter().enumerate() {
            let other = other.normalized();
            if !first.matches_description(other)? {
                return Err(format!(
                    "camera color metadata differ (camera 0: {first}; camera {}: {other})",
                    index + 1,
                ));
            }
            shared = shared.or(other);
        }
        shared.hdr_static = HdrStaticMetadata::reconcile(cameras);
        Ok((shared.normalized(), matrix))
    }
}

impl fmt::Display for ColorMetadata {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let normalized = self.normalized();
        let primaries = normalized
            .primaries
            .and_then(|p| p.name())
            .unwrap_or("unspecified");
        let transfer = normalized
            .transfer
            .and_then(|t| t.name())
            .unwrap_or("unspecified");
        let space = normalized
            .space
            .and_then(|s| s.name())
            .unwrap_or("unspecified");
        write!(
            f,
            "primaries={primaries}, transfer={transfer}, space={space}"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ffmpeg::color::{Primaries, Space, TransferCharacteristic};

    fn hlg_bt2020() -> ColorMetadata {
        ColorMetadata {
            primaries: Some(Primaries::BT2020),
            transfer: Some(TransferCharacteristic::ARIB_STD_B67),
            space: Some(Space::BT2020NCL),
            ..Default::default()
        }
    }

    fn pq_bt2020() -> ColorMetadata {
        ColorMetadata {
            primaries: Some(Primaries::BT2020),
            transfer: Some(TransferCharacteristic::SMPTE2084),
            space: Some(Space::BT2020NCL),
            ..Default::default()
        }
    }

    fn sdr_bt709() -> ColorMetadata {
        ColorMetadata {
            primaries: Some(Primaries::BT709),
            transfer: Some(TransferCharacteristic::BT709),
            space: Some(Space::BT709),
            ..Default::default()
        }
    }

    #[test]
    fn normalized_strips_unspecified_reserved_and_rgb() {
        let dirty = ColorMetadata {
            primaries: Some(Primaries::Unspecified),
            transfer: Some(TransferCharacteristic::Reserved),
            space: Some(Space::RGB),
            ..Default::default()
        };
        assert_eq!(dirty.normalized(), ColorMetadata::default());
        assert!(dirty.is_empty());

        let reserved0 = ColorMetadata {
            primaries: Some(Primaries::Reserved0),
            transfer: Some(TransferCharacteristic::Reserved0),
            space: Some(Space::Reserved),
            ..Default::default()
        };
        assert_eq!(reserved0.normalized(), ColorMetadata::default());
        assert!(reserved0.is_empty());
    }

    #[test]
    fn hdr_classification_identifies_hlg_pq_and_bt2020() {
        assert!(hlg_bt2020().is_hdr());
        assert!(pq_bt2020().is_hdr());
        assert!(!sdr_bt709().is_hdr());
        assert!(!ColorMetadata::default().is_hdr());
    }

    #[test]
    fn reconcile_rejects_incompatible_camera_color() {
        assert_eq!(
            ColorMetadata::reconcile(&[]).unwrap().0,
            ColorMetadata::default()
        );
        assert_eq!(
            ColorMetadata::reconcile(&[hlg_bt2020(), hlg_bt2020()])
                .unwrap()
                .0,
            hlg_bt2020()
        );
        assert!(ColorMetadata::reconcile(&[hlg_bt2020(), sdr_bt709()]).is_err());
        assert!(ColorMetadata::reconcile(&[hlg_bt2020(), ColorMetadata::default()]).is_err());
        assert!(ColorMetadata::reconcile(&[hlg_bt2020(), pq_bt2020()]).is_err());
        assert_eq!(
            ColorMetadata::reconcile(&[sdr_bt709(), ColorMetadata::default()])
                .unwrap()
                .0,
            sdr_bt709()
        );

        // Missing primaries on a BT.2020 NCL HLG camera reconcile with explicit BT.2020 primaries.
        let hlg_missing_primaries = ColorMetadata {
            primaries: None,
            ..hlg_bt2020()
        };
        assert_eq!(
            ColorMetadata::reconcile(&[hlg_bt2020(), hlg_missing_primaries])
                .unwrap()
                .0,
            hlg_bt2020()
        );
        assert_eq!(
            hlg_missing_primaries.primaries_kind(),
            ColorPrimaries::Bt2020
        );

        // Explicit BT.709 primaries are not overridden by a BT.2020 matrix tag.
        let explicit_bt709_primaries = ColorMetadata {
            primaries: Some(Primaries::BT709),
            transfer: Some(TransferCharacteristic::ARIB_STD_B67),
            space: Some(Space::BT2020NCL),
            ..Default::default()
        };
        assert_eq!(
            explicit_bt709_primaries.primaries_kind(),
            ColorPrimaries::Bt709
        );
        assert!(ColorMetadata::reconcile(&[hlg_bt2020(), explicit_bt709_primaries]).is_err());

        // ColorMetadata::is_hdr matches YuvColor::is_hdr across explicit and partial combinations.
        let sdr_bt709_on_bt2020_matrix = ColorMetadata {
            primaries: Some(Primaries::BT709),
            transfer: Some(TransferCharacteristic::BT709),
            space: Some(Space::BT2020NCL),
            ..Default::default()
        };
        for meta in [
            ColorMetadata::default(),
            sdr_bt709(),
            hlg_bt2020(),
            pq_bt2020(),
            hlg_missing_primaries,
            explicit_bt709_primaries,
            sdr_bt709_on_bt2020_matrix,
            ColorMetadata {
                primaries: None,
                transfer: None,
                space: Some(Space::BT2020NCL),
                ..Default::default()
            },
        ] {
            let yuv = reco_core::render::color::YuvColor {
                matrix: meta.matrix().unwrap_or(YuvMatrix::Bt709),
                transfer: meta.transfer_kind(),
                primaries: meta.primaries_kind(),
                ..Default::default()
            };
            assert_eq!(
                meta.is_hdr(),
                yuv.is_hdr(),
                "is_hdr mismatch for {meta} vs {yuv:?}"
            );
        }
        assert!(!sdr_bt709_on_bt2020_matrix.is_hdr());

        // YuvColor -> ColorMetadata preserves HDR transfer, primaries, and matrix.
        let yuv_pq = reco_core::render::color::YuvColor {
            matrix: YuvMatrix::Bt2020Ncl,
            transfer: ColorTransfer::Pq,
            primaries: ColorPrimaries::Bt2020,
            ..Default::default()
        };
        assert_eq!(ColorMetadata::from_yuv_color(yuv_pq), pq_bt2020());
        assert_eq!(
            ColorMetadata::from_yuv_color(reco_core::render::color::YuvColor::default()),
            ColorMetadata::sdr_bt709()
        );
    }

    #[test]
    fn display_formats_known_and_unspecified_fields() {
        assert_eq!(
            hlg_bt2020().to_string(),
            "primaries=bt2020, transfer=arib-std-b67, space=bt2020nc"
        );
        assert_eq!(
            ColorMetadata::default().to_string(),
            "primaries=unspecified, transfer=unspecified, space=unspecified"
        );
    }

    #[test]
    fn or_backfills_only_missing_fields() {
        let partial_codecpar = ColorMetadata {
            primaries: Some(Primaries::Unspecified),
            transfer: None,
            space: Some(Space::BT2020NCL),
            ..Default::default()
        };
        let frame_vui = ColorMetadata {
            primaries: Some(Primaries::BT2020),
            transfer: Some(TransferCharacteristic::ARIB_STD_B67),
            space: Some(Space::BT709),
            ..Default::default()
        };
        assert_eq!(
            partial_codecpar.or(frame_vui),
            ColorMetadata {
                primaries: Some(Primaries::BT2020),
                transfer: Some(TransferCharacteristic::ARIB_STD_B67),
                space: Some(Space::BT2020NCL),
                ..Default::default()
            }
        );
        assert_eq!(ColorMetadata::default().or(hlg_bt2020()), hlg_bt2020());
    }

    #[test]
    fn hdr_static_metadata_reconciles_strips_on_sdr_and_drops_clli_on_grade() {
        let mdcv_a = SideDataBuf::from_slice(&[1u8; 88]);
        let mdcv_b = SideDataBuf::from_slice(&[2u8; 88]);
        let clli_a = SideDataBuf::from_slice(&[3u8; 8]);
        let clli_b = SideDataBuf::from_slice(&[4u8; 8]);
        let amve_a = SideDataBuf::from_slice(&[5u8; 24]);

        let mut cam0 = pq_bt2020();
        cam0.hdr_static = HdrStaticMetadata {
            mastering_display: mdcv_a,
            content_light: clli_a,
            ambient_viewing: amve_a,
        };
        let mut cam1_same = pq_bt2020();
        cam1_same.hdr_static = cam0.hdr_static;
        let (reconciled, _) = ColorMetadata::reconcile(&[cam0, cam1_same]).unwrap();
        assert_eq!(reconciled.hdr_static, cam0.hdr_static);
        assert!(reconciled.hdr_static.has_mastering_display());
        assert!(reconciled.hdr_static.has_content_light());
        assert!(reconciled.hdr_static.has_ambient_viewing());

        // Differing content light drops only clli; differing mdcv drops mdcv even if cam2 matches cam0.
        let mut cam1_diff = pq_bt2020();
        cam1_diff.hdr_static = HdrStaticMetadata {
            mastering_display: mdcv_b,
            content_light: clli_b,
            ambient_viewing: None,
        };
        let (mixed, _) = ColorMetadata::reconcile(&[cam0, cam1_diff, cam0]).unwrap();
        assert!(!mixed.hdr_static.has_mastering_display());
        assert!(!mixed.hdr_static.has_content_light());
        assert!(mixed.hdr_static.has_ambient_viewing());

        // SDR normalization strips static HDR metadata.
        let mut sdr = sdr_bt709();
        sdr.hdr_static = cam0.hdr_static;
        assert!(sdr.normalized().hdr_static.is_empty());

        // Grading strips stale clli while preserving mdcv and amve.
        let graded = cam0.hdr_static.without_content_light();
        assert!(graded.has_mastering_display());
        assert!(!graded.has_content_light());
        assert!(graded.has_ambient_viewing());
    }

    #[test]
    fn resolves_supported_matrices_and_rejects_constant_luminance() {
        assert_eq!(ColorMetadata::default().matrix().unwrap(), YuvMatrix::Bt709);
        let partial_hdr = ColorMetadata {
            space: None,
            ..hlg_bt2020()
        };
        assert_eq!(partial_hdr.matrix().unwrap(), YuvMatrix::Bt2020Ncl);
        assert_eq!(partial_hdr.with_matrix(YuvMatrix::Bt2020Ncl), hlg_bt2020());
        for space in [Space::SMPTE170M, Space::BT470BG] {
            let metadata = ColorMetadata {
                space: Some(space),
                ..Default::default()
            };
            assert_eq!(metadata.matrix().unwrap(), YuvMatrix::Bt601);
            assert_eq!(metadata.with_matrix(YuvMatrix::Bt601), metadata);
        }
        assert!(
            ColorMetadata {
                space: Some(Space::BT2020CL),
                ..hlg_bt2020()
            }
            .matrix()
            .is_err()
        );
    }
}
