//! Pure FFmpeg encoder option construction and AVOption validation.
//!
//! Translates [`Quality`], output geometry/frame rate/bit depth, delivery mode,
//! and optional preset overrides into an FFmpeg [`ffmpeg::Dictionary`] by
//! interpreting [`QualityModel`], [`CodecBitrateBudget`], and [`BFramePolicy`]
//! from the declarative catalog (with graceful FFmpeg-default + suffix fallback
//! for custom user-supplied encoder names).

extern crate ffmpeg_next as ffmpeg;

use super::EncodeError;
use super::catalog::{
    BFramePolicy, CodecBitrateBudget, EncoderFamily, QualityModel, find_encoder_spec,
};
use crate::output::{BitDepth, Codec, Quality, QualityPreset};

/// Default offline GOP duration in seconds (2-second keyframe cadence).
pub(super) const DEFAULT_OFFLINE_GOP_SECS: f64 = 2.0;

/// Exponent for sublinear frame-rate bitrate scaling relative to 30 fps
/// (`(fps / 30)^0.55` -> `1.0x` at 30 fps, `~1.46x` at 60 fps).
pub(super) const FPS_BITRATE_EXPONENT: f64 = 0.55;

/// Extra bitrate headroom multiplier for 10-bit / HDR HEVC output.
pub(super) const TEN_BIT_BITRATE_MULTIPLIER: f64 = 1.20;

/// Fixed libx264 thread cap on Tegra (Jetson) platforms to leave CPU headroom
/// for capture and pairing threads.
const TEGRA_X264_THREADS: &str = "4";

/// Delivery context that governs bitrate scaling, VBV buffer sizing, and B-frames.
#[derive(Debug, Clone, Copy)]
pub(super) struct EncodeContext {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) fps: f64,
    pub(super) bit_depth: BitDepth,
    /// True for live streaming, fragmented MP4, or low-latency replay recording.
    pub(super) is_live: bool,
    /// Whether offline B-frame reordering may be enabled for encoders whose
    /// [`BFramePolicy`] allows it (can be forced `false` during hardware retry).
    pub(super) allow_b_frames: bool,
}

impl EncodeContext {
    #[cfg(test)]
    pub(super) const fn offline_1080p30() -> Self {
        Self {
            width: 1920,
            height: 1080,
            fps: 30.0,
            bit_depth: BitDepth::Eight,
            is_live: false,
            allow_b_frames: true,
        }
    }

    pub(super) fn bufsize_multiplier(self) -> u32 {
        if self.is_live { 1 } else { 2 }
    }
}

/// Compute the default offline GOP length (in frames) for `fps` (2 seconds, >= 1).
pub(super) fn default_gop_size(fps: f64) -> u32 {
    let sanitized = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        30.0
    };
    (sanitized * DEFAULT_OFFLINE_GOP_SECS).round().max(1.0) as u32
}

/// Scale a 1080p30-tuned bitrate baseline (Mbps) by output pixel area,
/// frame rate, and bit depth.
///
/// - Resolution factor: `(width * height) / (1920 * 1080)`, clamped to `[0.5x, 8.0x]`.
/// - Frame-rate factor: `(fps / 30.0).clamp(0.5, 4.0).powf(0.55)` (`1.0x` at 30 fps,
///   `~1.46x` at 60 fps, `~0.89x` at 24 fps).
/// - 10-bit / HDR headroom: `1.20x` for [`BitDepth::Ten`].
/// - Always returns `>= 1` Mbps.
pub(super) fn scale_bitrate_mbps(
    base_1080p30_mbps: u32,
    width: u32,
    height: u32,
    fps: f64,
    bit_depth: BitDepth,
) -> u32 {
    let res_scale = (f64::from(width) * f64::from(height) / (1920.0 * 1080.0)).clamp(0.5, 8.0);
    let sanitized_fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        30.0
    };
    let fps_scale = (sanitized_fps / 30.0)
        .clamp(0.5, 4.0)
        .powf(FPS_BITRATE_EXPONENT);
    let hdr_scale = match bit_depth {
        BitDepth::Eight => 1.0,
        BitDepth::Ten => TEN_BIT_BITRATE_MULTIPLIER,
    };
    ((f64::from(base_1080p30_mbps) * res_scale * fps_scale * hdr_scale).round() as u32).max(1)
}

/// Piecewise-linear interpolation through `(25 -> fast, 50 -> balanced, 75 -> high)`,
/// extrapolating smoothly to `0` and `100` and clamping to `[min_bound, max_bound]`.
///
/// Guarantees exact preset agreement: `Value(25) == Fast`, `Value(50) == Balanced`,
/// `Value(75) == High`, whether the native scale ascends (VideoToolbox, MF) or
/// descends (CRF, CQ, QP).
pub(super) fn interpolate_quality(
    q: u8,
    fast: f64,
    balanced: f64,
    high: f64,
    min_bound: f64,
    max_bound: f64,
) -> f64 {
    let q = f64::from(q.min(100));
    let raw = if q <= 50.0 {
        fast + ((q - 25.0) / 25.0) * (balanced - fast)
    } else {
        balanced + ((q - 50.0) / 25.0) * (high - balanced)
    };
    raw.clamp(min_bound, max_bound)
}

/// Piecewise-linear bitrate (1080p30 Mbps) for normalized numeric quality `0..=100`:
/// `q = 0 -> 0.5 * fast`, `q = 25 -> fast`, `q = 50 -> balanced`,
/// `q = 75 -> high`, `q = 100 -> 2.0 * high`.
pub(super) fn interpolate_bitrate_mbps(q: u8, fast: u32, balanced: u32, high: u32) -> u32 {
    let q = f64::from(q.min(100));
    let (f, b, h) = (f64::from(fast), f64::from(balanced), f64::from(high));
    let raw = if q <= 25.0 {
        let low = (f * 0.5).max(1.0);
        low + (q / 25.0) * (f - low)
    } else if q <= 50.0 {
        f + ((q - 25.0) / 25.0) * (b - f)
    } else if q <= 75.0 {
        b + ((q - 50.0) / 25.0) * (h - b)
    } else {
        h + ((q - 75.0) / 25.0) * h
    };
    (raw.round() as u32).max(1)
}

fn budget_for_quality(budget: CodecBitrateBudget, quality: Quality) -> (u32, u32) {
    match quality {
        Quality::Preset(preset) => budget.tier(preset),
        Quality::Value(q) => (
            interpolate_bitrate_mbps(q, budget.fast.0, budget.balanced.0, budget.high.0),
            interpolate_bitrate_mbps(q, budget.fast.1, budget.balanced.1, budget.high.1),
        ),
    }
}

fn format_scaled_mbps(base_mbps: u32, ctx: EncodeContext) -> String {
    format!(
        "{}M",
        scale_bitrate_mbps(base_mbps, ctx.width, ctx.height, ctx.fps, ctx.bit_depth)
    )
}

fn set_maxrate_and_bufsize(
    opts: &mut ffmpeg::Dictionary<'static>,
    base_maxrate_mbps: u32,
    ctx: EncodeContext,
) {
    let scaled_max = scale_bitrate_mbps(
        base_maxrate_mbps,
        ctx.width,
        ctx.height,
        ctx.fps,
        ctx.bit_depth,
    );
    let bufsize = scaled_max.saturating_mul(ctx.bufsize_multiplier());
    opts.set("maxrate", &format!("{scaled_max}M"));
    opts.set("bufsize", &format!("{bufsize}M"));
}

fn is_tegra_platform() -> bool {
    std::path::Path::new("/etc/nv_tegra_release").exists()
        || std::fs::read_to_string("/proc/device-tree/compatible")
            .unwrap_or_default()
            .contains("nvidia,tegra")
}

fn effective_preset(quality: Quality) -> QualityPreset {
    match quality {
        Quality::Preset(preset) => preset,
        Quality::Value(65..) => QualityPreset::High,
        Quality::Value(35..) => QualityPreset::Balanced,
        Quality::Value(_) => QualityPreset::Fast,
    }
}

fn codec_from_name(name: &str) -> Codec {
    if name.starts_with("hevc_") || name.contains("265") {
        Codec::HEVC
    } else if name.starts_with("av1_") || name.contains("av1") {
        Codec::AV1
    } else {
        Codec::H264
    }
}

fn apply_quality_model(
    opts: &mut ffmpeg::Dictionary<'static>,
    name: &str,
    codec: Codec,
    family: EncoderFamily,
    model: QualityModel,
    quality: Quality,
    ctx: EncodeContext,
) {
    let tier_preset = effective_preset(quality);
    let budget = CodecBitrateBudget::for_codec(codec);
    let (target_base, maxrate_base) = budget_for_quality(budget, quality);

    match model {
        QualityModel::NvencVbr {
            fast,
            balanced,
            high,
            profile,
            spatial_aq,
            temporal_aq,
        } => {
            let tier = match tier_preset {
                QualityPreset::Fast => fast,
                QualityPreset::Balanced => balanced,
                QualityPreset::High => high,
            };
            opts.set("preset", tier.preset);
            opts.set("tune", "hq");
            opts.set("rc", "vbr");
            let cq = match quality {
                Quality::Preset(_) => tier.cq.to_string(),
                Quality::Value(q) => format!(
                    "{:.2}",
                    interpolate_quality(
                        q,
                        f64::from(fast.cq),
                        f64::from(balanced.cq),
                        f64::from(high.cq),
                        12.0,
                        45.0,
                    )
                ),
            };
            opts.set("cq", &cq);
            opts.set("b", &format_scaled_mbps(target_base, ctx));
            set_maxrate_and_bufsize(opts, maxrate_base, ctx);
            if let Some(profile) = profile {
                opts.set("profile", profile);
            }
            if spatial_aq {
                opts.set("spatial-aq", "1");
            }
            if temporal_aq {
                opts.set("temporal-aq", "1");
            }
        }
        QualityModel::Qsv {
            fast_gq,
            balanced_gq,
            high_gq,
            profile,
        } => {
            let speed = match tier_preset {
                QualityPreset::Fast => "veryfast",
                QualityPreset::Balanced => "medium",
                QualityPreset::High => "slow",
            };
            let gq = match quality {
                Quality::Preset(QualityPreset::Fast) => fast_gq.to_string(),
                Quality::Preset(QualityPreset::Balanced) => balanced_gq.to_string(),
                Quality::Preset(QualityPreset::High) => high_gq.to_string(),
                Quality::Value(q) => format!(
                    "{:.0}",
                    interpolate_quality(
                        q,
                        f64::from(fast_gq),
                        f64::from(balanced_gq),
                        f64::from(high_gq),
                        12.0,
                        45.0,
                    )
                ),
            };
            opts.set("preset", speed);
            opts.set("global_quality", &gq);
            set_maxrate_and_bufsize(opts, maxrate_base, ctx);
            if let Some(profile) = profile {
                opts.set("profile", profile);
            }
        }
        QualityModel::VideoToolbox {
            fast_quality,
            balanced_quality,
            high_quality,
            profile,
        } => {
            // VideoToolbox quality maps to kVTCompressionPropertyKey_Quality
            // (0.0-1.0 float, FFmpeg divides global_quality by 100). Pair
            // global_quality with a scaled maxrate/bufsize ceiling matching NVENC.
            let vt_q = match quality {
                Quality::Preset(QualityPreset::Fast) => fast_quality,
                Quality::Preset(QualityPreset::Balanced) => balanced_quality,
                Quality::Preset(QualityPreset::High) => high_quality,
                Quality::Value(q) => interpolate_quality(
                    q,
                    f64::from(fast_quality),
                    f64::from(balanced_quality),
                    f64::from(high_quality),
                    30.0,
                    90.0,
                )
                .round() as u8,
            };
            opts.set("global_quality", &vt_q.to_string());
            set_maxrate_and_bufsize(opts, maxrate_base, ctx);
            opts.set("profile", profile);
        }
        QualityModel::VaapiQp {
            fast_qp,
            balanced_qp,
            high_qp,
            use_global_quality,
            profile,
        } => {
            let (min_bound, max_bound) = if use_global_quality {
                (40.0, 220.0)
            } else {
                (12.0, 45.0)
            };
            let qp = match quality {
                Quality::Preset(QualityPreset::Fast) => fast_qp.to_string(),
                Quality::Preset(QualityPreset::Balanced) => balanced_qp.to_string(),
                Quality::Preset(QualityPreset::High) => high_qp.to_string(),
                Quality::Value(q) => format!(
                    "{:.0}",
                    interpolate_quality(
                        q,
                        f64::from(fast_qp),
                        f64::from(balanced_qp),
                        f64::from(high_qp),
                        min_bound,
                        max_bound,
                    )
                ),
            };
            if use_global_quality {
                opts.set("rc_mode", "CQP");
                opts.set("global_quality", &qp);
            } else {
                opts.set("qp", &qp);
            }
            if let Some(profile) = profile {
                opts.set("profile", profile);
            }
        }
        QualityModel::AmfCqp {
            fast_qp,
            balanced_qp,
            high_qp,
        } => {
            let speed = match tier_preset {
                QualityPreset::Fast => "speed",
                QualityPreset::Balanced => "balanced",
                QualityPreset::High => "quality",
            };
            let qp = match quality {
                Quality::Preset(QualityPreset::Fast) => fast_qp.to_string(),
                Quality::Preset(QualityPreset::Balanced) => balanced_qp.to_string(),
                Quality::Preset(QualityPreset::High) => high_qp.to_string(),
                Quality::Value(q) => format!(
                    "{:.0}",
                    interpolate_quality(
                        q,
                        f64::from(fast_qp),
                        f64::from(balanced_qp),
                        f64::from(high_qp),
                        12.0,
                        45.0,
                    )
                ),
            };
            opts.set("quality", speed);
            opts.set("qp_i", &qp);
            opts.set("qp_p", &qp);
            opts.set("rc", "cqp");
        }
        QualityModel::MediaFoundation {
            fast_quality,
            balanced_quality,
            high_quality,
        } => {
            // FFmpeg's `mfenc.c` forwards `rate_control` (`AVEncCommonRateControlMode`),
            // `quality` (`AVEncCommonQuality`), and `b` (`MF_MT_AVG_BITRATE` and
            // `AVEncCommonMeanBitRate`). Setting `rate_control=quality` enables
            // quality-based VBR on compliant MFTs, while a positive scaled `b`
            // satisfies MFTs that require `MF_MT_AVG_BITRATE > 0` and avoids
            // FFmpeg's 200 kbps default on MFTs that fall back to VBR/CBR.
            let mf_q = match quality {
                Quality::Preset(QualityPreset::Fast) => fast_quality,
                Quality::Preset(QualityPreset::Balanced) => balanced_quality,
                Quality::Preset(QualityPreset::High) => high_quality,
                Quality::Value(q) => interpolate_quality(
                    q,
                    f64::from(fast_quality),
                    f64::from(balanced_quality),
                    f64::from(high_quality),
                    35.0,
                    95.0,
                )
                .round() as u8,
            };
            opts.set("rate_control", "quality");
            opts.set("quality", &mf_q.to_string());
            opts.set("b", &format_scaled_mbps(target_base, ctx));
        }
        QualityModel::SoftwareCrf {
            fast,
            balanced,
            high,
            profile,
            integer_crf,
            tegra_thread_cap,
        } => {
            let tier = match tier_preset {
                QualityPreset::Fast => fast,
                QualityPreset::Balanced => balanced,
                QualityPreset::High => high,
            };
            opts.set("preset", tier.preset);
            let crf = match quality {
                Quality::Preset(_) => tier.crf.to_string(),
                Quality::Value(q) => {
                    let interp = interpolate_quality(
                        q,
                        f64::from(fast.crf),
                        f64::from(balanced.crf),
                        f64::from(high.crf),
                        12.0,
                        50.0,
                    );
                    if integer_crf {
                        format!("{interp:.0}")
                    } else {
                        format!("{interp:.2}")
                    }
                }
            };
            opts.set("crf", &crf);
            if let Some(profile) = profile {
                opts.set("profile", profile);
            }
            if tegra_thread_cap && is_tegra_platform() {
                // On Tegra (Jetson), limit threads to avoid starving capture
                // and pairing threads (x264 defaults to num_cpus).
                log::info!(
                    "Tegra platform detected, limiting {name} to {TEGRA_X264_THREADS} threads"
                );
                opts.set("threads", TEGRA_X264_THREADS);
            }
        }
        QualityModel::SoftwareAomCrf {
            fast,
            balanced,
            high,
        } => {
            let tier = match tier_preset {
                QualityPreset::Fast => fast,
                QualityPreset::Balanced => balanced,
                QualityPreset::High => high,
            };
            let crf = match quality {
                Quality::Preset(_) => tier.crf.to_string(),
                Quality::Value(q) => format!(
                    "{:.0}",
                    interpolate_quality(
                        q,
                        f64::from(fast.crf),
                        f64::from(balanced.crf),
                        f64::from(high.crf),
                        16.0,
                        50.0,
                    )
                ),
            };
            // FFmpeg libaom-av1 requires b=0 for pure CRF mode; otherwise it
            // applies a constrained-quality cap at FFmpeg's 200 kbps default.
            opts.set("b", "0");
            opts.set("crf", &crf);
            opts.set("cpu-used", tier.cpu_used);
            opts.set("row-mt", "1");
        }
        QualityModel::DriverDefault => {
            if family == EncoderFamily::V4l2M2m {
                log::info!("Encoder '{name}' uses driver quality defaults");
            } else {
                log::info!(
                    "Encoder '{name}' has no quality presets configured, using FFmpeg defaults"
                );
            }
        }
    }
}

fn apply_fallback_numeric_quality(
    opts: &mut ffmpeg::Dictionary<'static>,
    name: &str,
    q: u8,
    ctx: EncodeContext,
) {
    let codec = codec_from_name(name);
    let budget = CodecBitrateBudget::for_codec(codec);
    let (_, maxrate_base) = budget_for_quality(budget, Quality::Value(q));

    match EncoderFamily::from_suffix(name) {
        Some(EncoderFamily::VideoToolbox) => {
            let vt_q = interpolate_quality(q, 50.0, 60.0, 75.0, 30.0, 90.0).round() as u8;
            opts.set("global_quality", &vt_q.to_string());
            set_maxrate_and_bufsize(opts, maxrate_base, ctx);
        }
        Some(EncoderFamily::Nvenc) => {
            let cq = interpolate_quality(q, 28.0, 23.0, 19.0, 12.0, 45.0);
            opts.set("cq", &format!("{cq:.2}"));
        }
        Some(EncoderFamily::Qsv) => {
            let gq = interpolate_quality(q, 28.0, 23.0, 19.0, 12.0, 45.0);
            opts.set("global_quality", &format!("{gq:.0}"));
        }
        Some(EncoderFamily::Vaapi) => {
            let qp = interpolate_quality(q, 28.0, 23.0, 19.0, 12.0, 45.0);
            opts.set("qp", &format!("{qp:.0}"));
        }
        Some(EncoderFamily::Amf) => {
            let qp = format!(
                "{:.0}",
                interpolate_quality(q, 28.0, 23.0, 19.0, 12.0, 45.0)
            );
            opts.set("qp_i", &qp);
            opts.set("qp_p", &qp);
        }
        Some(EncoderFamily::MediaFoundation) => {
            let mf_q = interpolate_quality(q, 60.0, 75.0, 85.0, 35.0, 95.0).round() as u8;
            opts.set("rate_control", "quality");
            opts.set("quality", &mf_q.to_string());
        }
        _ => {}
    }
}

/// Build encoder-specific FFmpeg options, including declarative B-frame policy.
pub(super) fn build_encoder_opts(
    name: &str,
    quality: Quality,
    preset_override: Option<&str>,
    ctx: EncodeContext,
) -> ffmpeg::Dictionary<'static> {
    let mut opts = ffmpeg::Dictionary::new();
    let allow_offline_b_frames = ctx.allow_b_frames && !ctx.is_live;

    if let Some(spec) = find_encoder_spec(name) {
        apply_quality_model(
            &mut opts,
            name,
            spec.codec,
            spec.family,
            spec.quality_model,
            quality,
            ctx,
        );
        if let Some(bf) = spec.b_frames.effective_bf(allow_offline_b_frames) {
            opts.set("bf", &bf.to_string());
        }
    } else {
        log::info!("Encoder '{name}' has no quality presets configured, using FFmpeg defaults");
        if let Quality::Value(q) = quality {
            apply_fallback_numeric_quality(&mut opts, name, q, ctx);
        }
        if let Some(bf) = BFramePolicy::Disabled.effective_bf(allow_offline_b_frames) {
            opts.set("bf", &bf.to_string());
        }
    }

    if ctx.bit_depth == BitDepth::Ten {
        opts.set("profile", "main10");
    }

    if let Some(preset) = preset_override {
        opts.set("preset", preset);
    }

    opts
}

/// Reject option keys not recognized by the encoder or its private AVOptions.
pub(super) fn validate_encoder_options(
    encoder: &ffmpeg::encoder::video::Video,
    options: &ffmpeg::Dictionary<'_>,
) -> Result<(), EncodeError> {
    for (key, _) in options.iter() {
        let key_c = std::ffi::CString::new(key)
            .map_err(|_| EncodeError::InvalidConfig("encoder option contains a NUL byte".into()))?;
        // SAFETY: the encoder and its private AVOptions context are alive; this only looks up an option.
        let option = unsafe {
            ffmpeg::sys::av_opt_find(
                encoder.as_ptr().cast_mut().cast(),
                key_c.as_ptr(),
                std::ptr::null(),
                0,
                ffmpeg::sys::AV_OPT_SEARCH_CHILDREN,
            )
        };
        if option.is_null() {
            return Err(EncodeError::InvalidConfig(format!(
                "encoder does not support option {key}"
            )));
        }
    }
    Ok(())
}
