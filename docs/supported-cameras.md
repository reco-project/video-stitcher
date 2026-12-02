# Supported Cameras

Reco works with any fixed camera rig that produces FFmpeg-decodable video or RTSP streams — including GoPro, DJI Osmo Action, Insta360, Sony, and generic wide-angle or IP cameras.

## Camera & Rig Requirements

- **Fixed stereo mount (`LShape`)** — Two wide-angle or fisheye cameras mounted rigidly side-by-side with overlapping horizontal field of view. Disable electronic stabilization (such as HyperSmooth or horizon leveling) on fixed rigs so camera extrinsics stay constant.
- **Resolution & frame rate** — Per-camera dimensions must be within `64`–`8192` px (up to 16 MP per camera during calibration). Both cameras must record at the **same constant frame rate** and constant resolution throughout a clip.
- **Uncropped sensor frames** — Uniform downscaling is handled automatically via lens rescaling, but arbitrary cropping invalidates camera intrinsics.
- **Live sources** — Supports TCP RTSP streams (with shared clock or measured microsecond offset), plus optional feature-gated live capture via GStreamer (Linux/Jetson CSI), `libcamera` (`rpicam-vid` on Raspberry Pi CSI), direct V4L2 raw Bayer capture, and GoPro HTTP control (`--features gopro`, including `--sports-preset`).

## Projections

Calibration files use Schema v2 (`schema_version: 2`) and support three projection types:

| Projection | Cameras | Purpose |
| --- | --- | --- |
| `l-shape` (`LShape`) | 2 | Standard stereo wide-angle/fisheye rig projected onto perpendicular planes with smoothstep seam blending; supports pan/zoom, AI tracking, and native panorama export |
| `cylinder` (`Cylinder`) | 1 | Pre-stitched flat panorama mapped inside a cylinder for interactive framing and AI tracking |
| `panorama` (`Panorama`) | 2 | Fixed cylindrical chart wrapping a fitted `LShape` rig (`--panorama-arc`, `--panorama-vertical-fov`) without virtual-camera pan/zoom |

## KB4 Lens Model & Profiles

Reco uses the **Kannala-Brandt 4-coefficient fisheye model (KB4)** (`opencv_fisheye`) identically on CPU and GPU:

```text
θ_d = θ · (1 + k₁θ² + k₂θ⁴ + k₃θ⁶ + k₄θ⁸),   θ = atan(r)
```

Non-KB4 lens models (such as 6-coefficient `insta360`, `opencv_standard`, or Sony mesh profiles) are rejected.

### Built-in & Custom Profiles

- **Embedded Gyroflow database** — Reco ships **4,200+ KB4 profiles** from Gyroflow, searchable by camera and resolution in `reco-gui` (**Lens → Browse profiles…**).
- **Manual selection only** — Calibration never guesses a database profile from file metadata. If you do not supply a profile (`--left-profile` / `--right-profile` or the GUI lens picker), `reco-calibrate` estimates KB4 optics directly from the overlap region for stitching. Supplied profiles remain fixed during calibration.
- **Custom JSON formats** — Accepts both Reco flat lens JSON (`width`, `height`, `fx`, `fy`, `cx`, `cy`, `distortion: [k1, k2, k3, k4]`) and Gyroflow `opencv_fisheye` JSON files. Profiles rescale automatically when footage is uniformly resized.

## Temporal Sync & Verification

When no manual `--sync-offset` is provided, calibration synchronizes cameras in this order:

1. **Native IMU (gyroscope) sync** — Probes embedded telemetry across 30+ camera brands and correlates gyroscope magnitude when cameras record native gyro data (such as GoPro, Insta360, or Sony). Cameras that only emit fused quaternions skip IMU sync automatically. Accelerometer gravity vectors also initialize rig tilt and roll.
2. **Audio FFT cross-correlation** — Falls back to correlating ambient audio tracks (validated against noise floor and split-half agreement) so any camera with a microphone can sync automatically.
3. **Manual offset** — If neither signal is usable, Reco requests an explicit `--sync-offset <frames>` (right frame minus left frame; `0` if pre-synced).

Every calibration fits on the first synchronized frame pair and independently verifies overlap accuracy across held-out frames (upper, middle, and lower vertical bands). Unconfirmed fits are saved as `<output>.review.json` for visual inspection rather than silently overwriting a good calibration.
