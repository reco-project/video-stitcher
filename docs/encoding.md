# Encoding & Color

Reco prioritizes hardware video encoders across NVIDIA, Intel, Apple, and AMD, falling back to software encoders automatically when hardware is unavailable.

## Color & 10-Bit HDR

- **Color passthrough** — Supports `BT.709` (SDR), `BT.2020` (HDR HLG/PQ), and `BT.601`. Stitching, blending, and downsampling pass nonlinear RGB values through without tone-mapping or transfer conversion.
- **Consistent camera range** — Both cameras in a batch export must use the same color space and range. Encoded output is always written in standard limited (TV) range for broad player compatibility.
- **Output dimensions** — 8-bit NV12 outputs round width down to a multiple of 4 and height to even; 10-bit P010 outputs keep even width and height.
- **End-to-end 10-bit HDR** — Requires GPU rendering, native GPU 10-bit decode (host file decode is 8-bit), and one of the HEVC Main10 encoders listed below. Outputs include standard HDR container and bitstream metadata (`colr`, HEVC VUI, and Apple-compatible `hvc1` tags on MP4/MOV; `hevc_vaapi` retains `hev1`). 10-bit is not supported on H.264, AV1, FLV, RTMP, or live preview recording.

## Video Encoders

Encoders are tried in hardware-first order within each codec. Bitrate targets scale linearly from 1080p by output pixel area (clamped `0.5x`–`8x`), and numeric quality (`0–100`) maps to each backend's native scale where supported.

<!-- generated:encoders -->

## Containers, Audio & Streaming

<!-- generated:containers -->

- **Audio** — File and chained-clip exports pass through audio from one selected camera aligned to the output window (preserving sync across silent chapters). Live RTSP audio uses a bounded buffer.
- **Dual-output RTMP / RTMPS** — Streams H.264 + AAC/MP3 alongside a local file recording (synthesizing silent AAC if no source audio is present). Requires FFmpeg 8+ and isolates network failures so a dropped stream never interrupts the local recording.
