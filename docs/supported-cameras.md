# Supported Cameras

Reco works with any fixed camera rig that produces FFmpeg-decodable video or RTSP streams — including GoPro, DJI Osmo Action, Insta360, Sony, and generic wide-angle or IP cameras.

## Camera & Rig Requirements

- **Fixed multi-camera rig (`CameraRig`)** — Two or more wide-angle or fisheye cameras mounted rigidly with overlapping field of view (separate streams or frame-packed/stacked tiles). Disable electronic stabilization (such as HyperSmooth or horizon leveling) on fixed rigs so camera extrinsics stay constant.
- **Resolution & frame rate** — Direct in-memory calibration (`reco_calibrate::calibrate`, `crates/reco-calibrate/src/direct/intake.rs`) accepts luma planes within `64`–`8192` px per axis and up to **40 MP** (`40_000_000` px) per camera. File calibration (`reco calibrate` / `calibrate_videos`, `crates/reco-calibrate/src/video.rs`) downscales extracted luma to 960 px before fitting and rescales the fitted lenses back to source dimensions, clamping dimensions above `8192` px proportionally to fit `Calibration::validate` (covered by `rescale_calibration_to_sources_restores_full_and_ultra_high_res_lenses` in `crates/reco-calibrate/src/video.rs`). Rendering accepts lens dimensions up to `8192` px per axis (`Calibration::validate`). Each camera must record at a **constant frame rate (CFR)** and constant resolution throughout a clip (and across chained chapters of that camera). Mixed-FPS multi-camera rigs (for example `30 + 60 fps` or `29.97 + 59.94 fps`) are supported and paired at the slowest camera's cadence (`min(fps)`) without frame interpolation.
- **Uncropped sensor frames** — Uniform downscaling is handled automatically via lens rescaling, but arbitrary cropping invalidates camera intrinsics.
- **Live sources** — Supports TCP RTSP streams (with shared clock or measured microsecond offset), plus optional feature-gated live capture via GStreamer (Linux/Jetson CSI).

## Projections

Calibration files use Schema v4 (`schema_version: 4`) and support four S² input surfaces, each renderable through any `SphericalMap` (`Perspective`, `Panini`, `Equirectangular`, or `Cylinder`):

| Projection | Cameras | Purpose |
| --- | --- | --- |
| `camera-rig` (`CameraRig`) | 1–4 GPU (`N ≥ 1` CPU) | Calibrated SO(3) KB4 camera rig with weighted angular Voronoi blending; supports separate streams or stacked tiles (AI object detection requires separate streams; packed streams are rejected by `crates/reco-core/src/session/pose.rs`), pan/zoom, and native Panini/Equirectangular/Cylinder export |
| `panini` (`Panini`) | 1 | Pre-stitched Generalized Panini panorama mapped back to S² for interactive framing and AI tracking |
| `equirectangular` (`Equirectangular`) | 1 | Pre-stitched 180°/360° or cropped equirectangular panorama mapped to S² |
| `cylinder` (`Cylinder`) | 1 | Pre-stitched cylindrical panorama mapped to S² for interactive framing and AI tracking |

## KB4 Lens Model & Profiles

Reco uses the **Kannala-Brandt 4-coefficient fisheye model (KB4)** (`opencv_fisheye`) identically on CPU and GPU:

```text
θ_d = θ · (1 + k₁θ² + k₂θ⁴ + k₃θ⁶ + k₄θ⁸),   θ = atan(r)
```

Non-KB4 lens models (such as 6-coefficient `insta360`, `opencv_standard`, or Sony mesh profiles) are rejected.

### Built-in & Custom Profiles

- **Embedded Gyroflow database** — Reco ships **9,700+ KB4 profiles** from Gyroflow (plus curated built-in Reco profiles), searchable by camera and resolution in `reco-gui` (**Lens → Browse profiles...**).
- **Manual selection only** — Calibration never guesses a database profile from file metadata. If you do not supply a profile (`--left-profile` / `--right-profile` or the GUI lens picker), `reco-calibrate` estimates KB4 optics directly from the overlap region for stitching. Supplied profiles act as the optical model during calibration (with an optional bounded trim when photometric fit improves).
- **Custom JSON formats** — Accepts both Reco flat lens JSON (`width`, `height`, `fx`, `fy`, `cx`, `cy`, `distortion: [k1, k2, k3, k4]`) and Gyroflow `opencv_fisheye` JSON files. Profiles rescale automatically when footage is uniformly resized.

## Temporal Sync & Verification

When no manual `--sync-offset-ms` is provided, calibration synchronizes cameras in this order:

1. **Multi-probe audio sync (bandpass GCC-PHAT-β)** — Locks the global offset on a wide initial window (up to 60 s) using 300–5000 Hz bandpass GCC-PHAT-β (`β = 0.8`) with parabolic sub-sample interpolation, split-half verification, and video-relative audio track PTS alignment. On longer shared overlaps, pre-aligned 15 s drift probes estimate relative clock drift (`offset_0 + drift_ppm * 1e-6 * t`, in ppm) and persist `sync_drift_ppm` alongside `sync_offset_us` in the calibration document; calibration frame sampling, file decoding, playback, and stitching apply exact integer rational pairing and drift slips on camera 1 via `PairingSchedule` while keeping camera 0 as the unslipped reference timeline.
2. **Native IMU (gyroscope) FFT cross-correlation** — Falls back to overlap-normalized Pearson correlation of embedded native gyroscope magnitudes when audio is absent or uncorrelatable, rejecting ambiguous or periodic traces.
3. **Manual offset** — If neither signal is usable, Reco requests an explicit `--sync-offset-ms <ms>` (positive skips right leading media, negative skips left; `0` if pre-synced).

Accelerometer gravity leveling (`tilt` and `roll`) is decoupled from temporal sync and runs even when `--sync-offset-ms` is supplied, gated by cross-camera consistency in rig space (`crates/reco-calibrate/src/telemetry.rs`, `crates/reco-calibrate/src/pipeline.rs`).

Every calibration fits on the first synchronized frame pair (retrying once on the second pair if `>= 3` pairs exist and the first pair fails) and independently verifies overlap accuracy across the remaining held-out frames (upper, middle, and lower vertical bands). Unconfirmed fits are saved as `<output>.review.json` for visual inspection rather than silently overwriting a good calibration.
