# reco-calibrate

Stereo camera calibration for the reco `CameraRig` spherical projection.

## What it owns

- Direct image alignment on bounded luma images, using canonical core geometry. Coarse overlap discovery scores all four upright/inverted mounting combinations `(0, 0), (π, 0), (0, π), (π, π)` on low-resolution luminance with 3-axis placement polish, followed by multi-scale trust-region reflective (`basin::Trf`) fitting, bidirectional interior correspondence filtering, and fine refinement. See [overlap search](src/direct/overlap.rs) and [proposal fitting](src/direct/workflow.rs).
- Supplied optics and estimation of missing optics. Mixed-optics calibration preserves the supplied lens strictly (`direct::solver::tests::equal_bound_fixed_lenses_are_preserved_bit_for_bit`); when both profiles are supplied, a bounded per-camera `(fx, k1, cy)` trim pass may absorb unit-to-unit manufacturing tolerances while keeping `k2..k4` locked. Estimated optics describe stitching alignment, not independently certified lens profiles.
- Independent-frame overlap checks produce `Confirmed` or `NeedsReview`; contradictory measured alignment fails. `direct::confirmation::tests` exercises the assessment rule. An application must obtain explicit acceptance before applying or saving a reviewable result.
- Optional supplied optics from a Reco or Gyroflow profile file or the manual database picker. Each camera without a supplied lens is estimated from overlap.
- **Temporal sync** — 300–5000 Hz bandpass GCC-PHAT-β (`β = 0.8`) multi-probe audio cross-correlation with clock-drift fitting as primary, plus FFT native-gyroscope cross-correlation fallback when audio is absent.
- **IMU gravity leveling** — decoupled from temporal sync (`--sync-offset-ms` runs still level the rig when raw accelerometer data is available) with a cross-camera consistency gate in rig space.
- **Optional field-corner leveling & optical refinement** — supply four canonically ordered corners (`[far_left, far_right, near_right, near_left]`, mixing in-sensor `RigPoint::Source` observations and off-texture `RigPoint::Ray` directions, including corners >180° behind the camera) plus optional touchline points (`far_mid`, `near_mid`) to derive closed-form `Framing` (`yaw`, `tilt`, `roll`) without IMU and add off-texture-safe on-sensor orthogonality and touchline collinearity residuals to blind optical fitting (leaving supplied-profile trim untouched). Post-stitch `refine_with_field_corners` / `video::refine_video_with_field_corners` refine an existing calibration without repeating sync or coarse overlap discovery. Pure helpers `level_framing_from_field_corners` and `level_framing_from_rays` work without `io`.
- File calibration needs a measured or supplied temporal offset. If audio and IMU both fail, `reco calibrate` stops before fitting. Pass `--sync-offset-ms <ms>` (positive skips right leading media, negative skips left). Use `0` for synchronized recordings. The decoded-media test `unresolved_timing_stops_before_optics_and_explicit_zero_resumes` covers this distinction.
- **In-memory / live calibration** — pass tightly packed `LumaFrame` pairs directly to `reco_calibrate::calibrate` (no `io` feature required, zero chroma deinterleaving).
- `calibrate_videos` wraps probing, synchronization, frame extraction and native calibration. The first sampled pair fits the model and later pairs independently verify it (falling back once to the second pair when `>= 3` pairs exist and the first pair fails, without leaking the fitting pair into confirmation). `reco calibrate --frames 4` selects four pairs. A reviewable CLI result is retained in an explicit `.review.json` report; `--accept-unconfirmed` permits saving it as a calibration.
- `--left-profile` and `--right-profile` independently supply each camera's optics (preserving a single supplied lens strictly, or anchoring bounded per-camera `fx`/`k1`/`cy` trim when both are supplied). The GUI previews reviewable candidates without saving, covered by `explicit_candidate_preview_does_not_save_until_requested` in its calibration editor tests.

## Features

| Feature | Enables |
|---|---|
| `io` | FFmpeg-backed video file reading for `calibrate_videos` |
| `profiling` | Opt-in core tracing instrumentation |

## Build

```bash
cargo build -p reco-calibrate --features io   # file-based calibration (default for reco-cli)
cargo build -p reco-calibrate                  # live-only
```
