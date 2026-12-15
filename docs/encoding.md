# Encoding & Color

Reco selects hardware video encoders first across NVIDIA, Intel, Apple, and AMD, falling back to software encoders automatically when hardware is unavailable. Quality presets, numeric quality (`0–100`), bitrate budgets, B-frames, and pre-encode chroma siting are standardized across backends so exports behave predictably on every platform.

## Target Bitrate Budgets & Quality Scaling

Rate-controlled hardware encoders share one codec-level 1080p30 8-bit baseline (`target / maxrate` in Mbps):

| Codec | Fast (`25`) | Balanced (`50`) | High (`75`) |
| --- | --- | --- | --- |
| **H.264** | 8 / 12 Mbps | 12 / 18 Mbps | 20 / 30 Mbps |
| **HEVC** | 6 / 10 Mbps | 9 / 14 Mbps | 15 / 22 Mbps |
| **AV1** | 5 / 8 Mbps | 7 / 11 Mbps | 12 / 18 Mbps |

- **Output scaling** — Baselines scale from 1080p30 8-bit by pixel area `(w × h) / (1920 × 1080)` (clamped `0.5x–8x`), sublinear frame rate `(fps / 30)^0.55` (clamped `0.5x–4x`; `1.0x` at 30 fps, `~1.46x` at 60 fps, `~0.89x` at 24 fps), and `1.20x` headroom for 10-bit HEVC HDR.
- **VBV buffer sizing** — Whenever `maxrate` is set (NVENC, QuickSync, VideoToolbox), `bufsize` is `2 × maxrate` for offline file exports and `1 × maxrate` for live, fragmented, or low-latency outputs.
- **Unified numeric quality (`0–100`)** — Piecewise-linear mapping anchored so `25 = Fast`, `50 = Balanced`, and `75 = High` on every encoder that supports numeric quality, extrapolating monotonically down to `0` and up to `100` (`0.5x` Fast to `2.0x` High on bitrate ceilings).
- **Constant-quality backends** — Software CRF (`libx264`, `libx265`, `libsvtav1`, `libaom-av1` with `b=0`), VAAPI (`qp` for H.264/HEVC; `rc_mode=CQP` + `global_quality` for AV1), and AMF (`rc=cqp`) use matched per-tier quality anchors with no artificial bitrate cap.

## Delivery Modes, GOP & B-Frames

- **Default GOP** — Offline exports default to a 2-second keyframe interval (`round(fps × 2)`) unless `--gop` / `gop_size` is explicitly configured.
- **Offline B-frames (`bf=2`)** — Enabled automatically on non-fragmented local file exports (MP4, MOV, MKV) for H.264/HEVC NVENC and QuickSync, HEVC VideoToolbox, `libx264`, and `libx265` (option invariants covered by `crates/reco-io/src/ffmpeg/encoder/tests/catalog_invariants.rs`; monotonic DTS and `DTS <= PTS` packet ordering covered by `vfr_timing_invalid_pts_rejection_and_b_frame_dts_ordering` in `crates/reco-io/tests/encoder_pipeline.rs`). If a hardware driver rejects B-frames at open time, Reco retries the same encoder with `bf=0` before falling back to the next candidate (`crates/reco-io/src/ffmpeg/encoder.rs`).
- **Zero-reorder paths (`bf=0`)** — Live RTMP/RTMPS streams, FLV, fragmented MP4 (`Mp4Fragmented`), and low-latency preview/replay recording enforce `bf=0` (`DTS == PTS`). H.264 VideoToolbox, VAAPI, AMF, MediaFoundation, V4L2 M2M, and MediaCodec also emit `bf=0` for driver stability.
- **AV1 reordering** — Software AV1 encoders (`libsvtav1`, `libaom-av1`) manage alt-ref / internal frame reordering natively (`codec-managed`, `bf` omitted). Hardware AV1 encoders (`av1_nvenc`, `av1_qsv`, `av1_amf`, `av1_vaapi`) omit `bf` on offline exports (`offline-codec-managed`) and emit `bf=0` on live/fragmented/low-latency outputs or when retrying an offline open failure (such as short GOPs).

## Pre-Encode Sampling & Chroma Siting

- **Adaptive anisotropic RGSS** — Perspective warping uses exact single-tap bilinear sampling when both axes sample at `<= 1.35` texels/px (1:1, magnified, or mild perspective warps) to avoid unnecessary softening. Across `1.35–2.0` texels/px, 4-tap rotated-grid supersampling ramps per axis independently so oblique warps antialias the minified axis without blurring the unminified axis.
- **4:4:4 preview vs. 4:2:0 export** — Interactive preview renders directly to full-resolution 4:4:4 RGBA. Video encoding converts RGBA to 4:2:0 (`NV12` / `P010LE` / `YUV420P`) on the GPU (or matching CPU fallback) using a cosited-left `[1, 2, 1]/4` horizontal × `[1, 1]/2` vertical filter centered on even luma columns.
- **Explicit chroma location metadata** — Encoders tag streams and staging frames with `AVCHROMA_LOC_LEFT` (and HEVC VUI `chroma_sample_loc_type=0` via `hevc_metadata`), matching the `[1, 2, 1]/4` filter and eliminating the half-pixel horizontal chroma shift produced by naive 2×2 box averaging.

## Color, 10-Bit Pipeline & HDR Tone-Mapping

- **Color passthrough & single-pass HDR-to-SDR tone-mapping** — Supports `BT.709` (SDR), `BT.2020` (HDR HLG/PQ), and `BT.601`. When HDR passthrough is active (`--tone-map auto` on GPU 10-bit HEVC, or `--tone-map off`), nonlinear RGB passes through without transfer conversion. When targeting 8-bit SDR outputs (H.264, FLV/RTMP, `--cpu`, `--bit-depth 8`, or 8-bit interactive preview) or an explicit operator (`--tone-map bt2390` / `--tone-map reinhard`), HDR and BT.2020 wide-gamut sources are tone-mapped to SDR `BT.709` in the stitch pass with zero extra render passes and matching CPU/GPU parity (`<= 1 LSB`, verified by `host_p010_ramp_precision_and_cpu_gpu_hdr_tonemap_parity` in `crates/reco-core/src/stitch/gpu.rs`).
- **Consistent camera range** — All cameras in a batch export must use the same color space and range. Encoded output is always written in standard limited (TV) range for broad player compatibility.
- **Output dimensions** — 8-bit NV12 outputs round width down to a multiple of 4 and height to even; 10-bit P010 outputs keep even width and height.
- **End-to-end 10-bit pipeline (HDR and 10-bit SDR)** — Works across native GPU zero-copy decode and host 10-bit `P010` file decode (`--no-zero-copy` / software fallback, when the GPU supports `TEXTURE_FORMAT_16BIT_NORM`), rendering into `Rgb10a2Unorm` -> `P010LE` -> HEVC Main 10 (`--bit-depth auto` for HDR passthrough, or `--bit-depth 10` for 10-bit SDR BT.709 or 10-bit tone-mapped masters; covered by `stitch_hdr_sdr_defaults_guards_and_gpu_main10_roundtrip` in `crates/reco-io/tests/encoder_color_hdr.rs`). Outputs include container and bitstream colourimetry metadata (`colr`, HEVC VUI, and Apple-compatible `hvc1` tags on MP4/MOV; `hevc_vaapi` retains `hev1`). 10-bit output requires GPU rendering and HEVC Main 10 (incompatible with H.264, AV1, FLV, and RTMP).

## Video Encoders

Encoders are tried in hardware-first order within each codec (`hevc_mf` is excluded from automatic selection and requires explicit `--encoder hevc_mf`).

<!-- generated:encoders -->

## Containers, Audio & Streaming

<!-- generated:containers -->

- **Audio** — File and chained-clip exports pass through audio from one selected camera aligned to the output window (preserving sync across silent chapters). Live RTSP audio uses a bounded buffer.
- **Dual-output RTMP / RTMPS** — Streams H.264 + AAC/MP3 alongside a local file recording (synthesizing silent AAC if no source audio is present) through `reco_io::egress::PacketTee`, with bounded non-blocking queuing, keyframe-aligned overflow recovery, and reconnect isolation so a slow or dropped stream never blocks or aborts the local recording (covered by `crates/reco-io/src/egress/tests.rs`).

## Why Per-Frame ROI Encoding Is Not Enabled

FFmpeg exposes per-frame region-of-interest QP offsets via `AV_FRAME_DATA_REGIONS_OF_INTEREST`, which is occasionally proposed for weighting a playing field over static crowds. Upstream FFmpeg support is uneven across Reco's primary GPU backends:

- **Supported upstream** — `libx264` (requires AQ enabled), `libx265` (requires `aq-mode != 0`), `libvpx`, `vaapi` (driver/profile-dependent via `VAConfigAttribEncROI`), and `qsv` (H.264/HEVC only; not AV1).
- **Silently ignored upstream** — `nvenc`, `videotoolbox`, `amf`, and `mf`.

Because the main GPU export backends on NVIDIA, Apple Silicon, AMD Windows, and Windows MediaFoundation silently ignore ROI side data, Reco prioritizes portable quality levers that improve output consistently across every backend: standardized bitrate budgets, hardware spatial/temporal AQ (`spatial-aq`/`temporal-aq`), offline B-frames, adaptive anisotropic RGSS, and cosited-left chroma siting.
