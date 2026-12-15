//! Pure FFmpeg encoder option construction and AVOption validation.
//!
//! Translates [`Quality`], geometry/frame rate/bit depth, delivery mode, and
//! optional preset overrides into an FFmpeg [`ffmpeg::Dictionary`] using the
//! declarative [`QualityModel`], [`CodecBitrateBudget`], and [`BFramePolicy`].

extern crate ffmpeg_next as ffmpeg;

use super::EncodeError;
use super::catalog::{
    BFramePolicy, CodecBitrateBudget, EncoderFamily, QualityModel, find_encoder_spec,
};
use crate::output::{BitDepth, Codec, Quality, QualityPreset};

/// Default offline GOP duration in seconds (2-second keyframe cadence).
const DEFAULT_OFFLINE_GOP_SECS: f64 = 2.0;
const FPS_BITRATE_EXPONENT: f64 = 0.55;
const TEN_BIT_BITRATE_MULTIPLIER: f64 = 1.20;
const TEGRA_X264_THREADS: &str = "4";

/// Delivery context that governs bitrate scaling, VBV buffer sizing, and B-frames.
#[derive(Debug, Clone, Copy)]
pub(super) struct EncodeContext {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) fps: f64,
    pub(super) bit_depth: BitDepth,
    pub(super) is_live: bool,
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

    const fn bufsize_multiplier(self) -> u32 {
        if self.is_live { 1 } else { 2 }
    }
}

pub(super) fn default_gop_size(fps: f64) -> u32 {
    let fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        30.0
    };
    (fps * DEFAULT_OFFLINE_GOP_SECS).round().max(1.0) as u32
}

/// Scale a 1080p30 bitrate baseline (Mbps) by pixel area, frame rate, and bit depth.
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

/// Piecewise-linear interpolation through `(25 -> fast, 50 -> balanced, 75 -> high)`.
pub(super) fn interpolate_quality(q: u8, tiers: [u8; 3], bounds: (f64, f64)) -> f64 {
    let q = f64::from(q.min(100));
    let [fast, balanced, high] = tiers.map(f64::from);
    let raw = if q <= 50.0 {
        fast + ((q - 25.0) / 25.0) * (balanced - fast)
    } else {
        balanced + ((q - 50.0) / 25.0) * (high - balanced)
    };
    raw.clamp(bounds.0, bounds.1)
}

/// Piecewise-linear 1080p30 bitrate (Mbps): `0 -> 0.5*fast`, `25 -> fast`,
/// `50 -> balanced`, `75 -> high`, `100 -> 2.0*high`.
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

#[derive(Clone, Copy)]
enum MetricFormat {
    Float2,
    IntFmt,
    IntRound,
}

fn resolve_metric(
    tiers: [u8; 3],
    quality: Quality,
    bounds: (f64, f64),
    fmt: MetricFormat,
) -> String {
    match quality {
        Quality::Preset(preset) => tiers[preset.index()].to_string(),
        Quality::Value(q) => {
            let v = interpolate_quality(q, tiers, bounds);
            match fmt {
                MetricFormat::Float2 => format!("{v:.2}"),
                MetricFormat::IntFmt => format!("{v:.0}"),
                MetricFormat::IntRound => (v.round() as u8).to_string(),
            }
        }
    }
}

fn budget_for_quality(budget: CodecBitrateBudget, quality: Quality) -> (u32, u32) {
    match quality {
        Quality::Preset(preset) => budget.tier(preset),
        Quality::Value(q) => {
            let [f, b, h] = budget.tiers;
            (
                interpolate_bitrate_mbps(q, f.0, b.0, h.0),
                interpolate_bitrate_mbps(q, f.1, b.1, h.1),
            )
        }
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
    opts.set("maxrate", &format!("{scaled_max}M"));
    opts.set(
        "bufsize",
        &format!("{}M", scaled_max.saturating_mul(ctx.bufsize_multiplier())),
    );
}

fn is_tegra_platform() -> bool {
    std::path::Path::new("/etc/nv_tegra_release").exists()
        || std::fs::read_to_string("/proc/device-tree/compatible")
            .unwrap_or_default()
            .contains("nvidia,tegra")
}

const fn tier_index(quality: Quality) -> usize {
    match quality {
        Quality::Preset(preset) => preset.index(),
        Quality::Value(65..) => QualityPreset::High.index(),
        Quality::Value(35..) => QualityPreset::Balanced.index(),
        Quality::Value(_) => QualityPreset::Fast.index(),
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
    let idx = tier_index(quality);
    let (target_base, maxrate_base) =
        budget_for_quality(CodecBitrateBudget::for_codec(codec), quality);

    match model {
        QualityModel::NvencVbr {
            cq,
            presets,
            profile,
            spatial_aq,
            temporal_aq,
        } => {
            opts.set("preset", presets[idx]);
            opts.set("tune", "hq");
            opts.set("rc", "vbr");
            opts.set(
                "cq",
                &resolve_metric(cq, quality, (12.0, 45.0), MetricFormat::Float2),
            );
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
        QualityModel::Qsv { gq, profile } => {
            opts.set("preset", ["veryfast", "medium", "slow"][idx]);
            opts.set(
                "global_quality",
                &resolve_metric(gq, quality, (12.0, 45.0), MetricFormat::IntFmt),
            );
            set_maxrate_and_bufsize(opts, maxrate_base, ctx);
            if let Some(profile) = profile {
                opts.set("profile", profile);
            }
        }
        QualityModel::VideoToolbox {
            quality: tiers,
            profile,
        } => {
            opts.set(
                "global_quality",
                &resolve_metric(tiers, quality, (30.0, 90.0), MetricFormat::IntRound),
            );
            set_maxrate_and_bufsize(opts, maxrate_base, ctx);
            opts.set("profile", profile);
        }
        QualityModel::VaapiQp {
            qp,
            use_global_quality,
            profile,
        } => {
            let bounds = if use_global_quality {
                (40.0, 220.0)
            } else {
                (12.0, 45.0)
            };
            let val = resolve_metric(qp, quality, bounds, MetricFormat::IntFmt);
            if use_global_quality {
                opts.set("rc_mode", "CQP");
                opts.set("global_quality", &val);
            } else {
                opts.set("qp", &val);
            }
            if let Some(profile) = profile {
                opts.set("profile", profile);
            }
        }
        QualityModel::AmfCqp { qp } => {
            let val = resolve_metric(qp, quality, (12.0, 45.0), MetricFormat::IntFmt);
            opts.set("quality", ["speed", "balanced", "quality"][idx]);
            opts.set("qp_i", &val);
            opts.set("qp_p", &val);
            opts.set("rc", "cqp");
        }
        QualityModel::MediaFoundation { quality: tiers } => {
            opts.set("rate_control", "quality");
            opts.set(
                "quality",
                &resolve_metric(tiers, quality, (35.0, 95.0), MetricFormat::IntRound),
            );
            opts.set("b", &format_scaled_mbps(target_base, ctx));
        }
        QualityModel::SoftwareCrf {
            crf,
            presets,
            profile,
            integer_crf,
            tegra_thread_cap,
        } => {
            let fmt = if integer_crf {
                MetricFormat::IntFmt
            } else {
                MetricFormat::Float2
            };
            opts.set("preset", presets[idx]);
            opts.set("crf", &resolve_metric(crf, quality, (12.0, 50.0), fmt));
            if let Some(profile) = profile {
                opts.set("profile", profile);
            }
            if tegra_thread_cap && is_tegra_platform() {
                log::info!(
                    "Tegra platform detected, limiting {name} to {TEGRA_X264_THREADS} threads"
                );
                opts.set("threads", TEGRA_X264_THREADS);
            }
        }
        QualityModel::SoftwareAomCrf { crf, cpu_used } => {
            // libaom-av1 requires b=0 for pure CRF mode (otherwise capped at 200 kbps default).
            opts.set("b", "0");
            opts.set(
                "crf",
                &resolve_metric(crf, quality, (16.0, 50.0), MetricFormat::IntFmt),
            );
            opts.set("cpu-used", cpu_used[idx]);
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
    let quality = Quality::Value(q);
    let (_, maxrate_base) = budget_for_quality(
        CodecBitrateBudget::for_codec(codec_from_name(name)),
        quality,
    );
    let default_qp = [28, 23, 19];

    match EncoderFamily::from_suffix(name) {
        Some(EncoderFamily::VideoToolbox) => {
            opts.set(
                "global_quality",
                &resolve_metric([50, 60, 75], quality, (30.0, 90.0), MetricFormat::IntRound),
            );
            set_maxrate_and_bufsize(opts, maxrate_base, ctx);
        }
        Some(EncoderFamily::Nvenc) => opts.set(
            "cq",
            &resolve_metric(default_qp, quality, (12.0, 45.0), MetricFormat::Float2),
        ),
        Some(EncoderFamily::Qsv) => opts.set(
            "global_quality",
            &resolve_metric(default_qp, quality, (12.0, 45.0), MetricFormat::IntFmt),
        ),
        Some(EncoderFamily::Vaapi) => opts.set(
            "qp",
            &resolve_metric(default_qp, quality, (12.0, 45.0), MetricFormat::IntFmt),
        ),
        Some(EncoderFamily::Amf) => {
            let qp = resolve_metric(default_qp, quality, (12.0, 45.0), MetricFormat::IntFmt);
            opts.set("qp_i", &qp);
            opts.set("qp_p", &qp);
        }
        Some(EncoderFamily::MediaFoundation) => {
            opts.set("rate_control", "quality");
            opts.set(
                "quality",
                &resolve_metric([60, 75, 85], quality, (35.0, 95.0), MetricFormat::IntRound),
            );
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

    let family = if let Some(spec) = find_encoder_spec(name) {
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
        Some(spec.family)
    } else {
        log::info!("Encoder '{name}' has no quality presets configured, using FFmpeg defaults");
        if let Quality::Value(q) = quality {
            apply_fallback_numeric_quality(&mut opts, name, q, ctx);
        }
        if let Some(bf) = BFramePolicy::Disabled.effective_bf(allow_offline_b_frames) {
            opts.set("bf", &bf.to_string());
        }
        EncoderFamily::from_suffix(name)
    };

    match family {
        Some(EncoderFamily::MediaFoundation) => {
            // FFmpeg's `mfenc` defaults `hw_encoding=0`, which silently falls back to software MFTs.
            opts.set("hw_encoding", "1");
        }
        Some(EncoderFamily::VideoToolbox) => {
            // Set explicitly because unset `realtime` behaves inconsistently across macOS versions.
            opts.set("realtime", if ctx.is_live { "1" } else { "0" });
        }
        _ => {}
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
        // SAFETY: the encoder and its private AVOptions context are alive; read-only lookup.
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
