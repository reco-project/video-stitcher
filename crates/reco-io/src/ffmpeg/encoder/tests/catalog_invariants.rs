//! Compact table-driven invariant tests for the encoder catalog, option mapping,
//! Main 10 guards, B-frame delivery policy, and container muxer policy.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use ffmpeg_next::{self as ffmpeg, codec, format::Pixel};

use super::super::catalog::{
    ALL_ENCODERS, BFramePolicy, CodecBitrateBudget, EncoderFamily, QualityModel, find_encoder_spec,
    media_foundation_auto_allowed, specs_for_codec, vaapi_peer_encoder, validate_selection,
};
use super::super::container::{ContainerPolicy, HVC1_CODEC_TAG, OutputColor};
use super::super::options::{
    EncodeContext, build_encoder_opts, default_gop_size, scale_bitrate_mbps,
};
use super::super::{EncodeError, EncoderConfig, VideoEncoder};
use crate::ffmpeg::ColorMetadata;
use crate::output::{BitDepth, Codec, Container, Quality, QualityPreset};

fn opts_map(dict: &ffmpeg::Dictionary<'_>) -> BTreeMap<String, String> {
    dict.iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn parse_mbps(value: &str) -> u32 {
    value
        .strip_suffix('M')
        .expect("Mbps suffix")
        .parse()
        .expect("integer Mbps")
}

#[test]
fn catalog_order_staging_and_vaapi_peer_invariants() {
    let mut seen = HashSet::new();
    for spec in ALL_ENCODERS {
        assert!(seen.insert(spec.name), "duplicate {}", spec.name);
        assert_eq!(find_encoder_spec(spec.name), Some(spec));
        assert_eq!(
            spec.staging.uses_vaapi_upload(),
            spec.family == EncoderFamily::Vaapi
        );
        if spec.family == EncoderFamily::Vaapi {
            assert_eq!(spec.staging.encoder_pixel_format(), Pixel::VAAPI);
            assert_eq!(spec.staging.staging_pixel_format(), Pixel::NV12);
        } else if spec.is_hardware() {
            assert_eq!(spec.staging.encoder_pixel_format(), Pixel::NV12);
        } else {
            assert_eq!(spec.staging.encoder_pixel_format(), Pixel::YUV420P);
        }
    }
    assert_eq!(find_encoder_spec("nonexistent_encoder"), None);

    for (codec, expected_names) in [
        (
            Codec::H264,
            &[
                "h264_nvenc",
                "h264_qsv",
                "h264_videotoolbox",
                "h264_amf",
                "h264_vaapi",
                "h264_v4l2m2m",
                "h264_mediacodec",
                "h264_mf",
                "libx264",
            ][..],
        ),
        (
            Codec::HEVC,
            &[
                "hevc_nvenc",
                "hevc_qsv",
                "hevc_videotoolbox",
                "hevc_amf",
                "hevc_vaapi",
                "hevc_v4l2m2m",
                "hevc_mediacodec",
                "hevc_mf",
                "libx265",
            ][..],
        ),
        (
            Codec::AV1,
            &[
                "av1_nvenc",
                "av1_qsv",
                "av1_amf",
                "av1_vaapi",
                "libsvtav1",
                "libaom-av1",
            ][..],
        ),
    ] {
        let specs: Vec<_> = specs_for_codec(codec).collect();
        let names: Vec<_> = specs.iter().map(|s| s.name).collect();
        assert_eq!(names, expected_names, "{codec:?} order");
        // Hardware candidates always precede software fallbacks.
        assert!(
            specs
                .windows(2)
                .all(|w| w[0].is_hardware() || !w[1].is_hardware())
        );
    }

    assert_eq!(vaapi_peer_encoder("h264_qsv"), Some("h264_vaapi"));
    assert_eq!(vaapi_peer_encoder("hevc_qsv"), Some("hevc_vaapi"));
    assert_eq!(vaapi_peer_encoder("av1_qsv"), Some("av1_vaapi"));
    assert_eq!(vaapi_peer_encoder("h264_nvenc"), None);

    // `hevc_mf` is excluded from automatic selection while remaining usable explicitly.
    assert!(media_foundation_auto_allowed("h264_mf"));
    assert!(!media_foundation_auto_allowed("hevc_mf"));
    assert!(
        !find_encoder_spec("hevc_mf")
            .unwrap()
            .auto_candidate_allowed(BitDepth::Eight)
    );
    assert!(validate_selection("hevc_mf", &EncoderConfig::default()).is_ok());
}

#[test]
fn quality_keypoint_parity_monotonicity_and_bitrate_scaling() {
    let ctx = EncodeContext::offline_1080p30();
    let ctx_4k = EncodeContext {
        width: 3840,
        height: 2160,
        ..ctx
    };

    for spec in ALL_ENCODERS {
        // Never emit CLI stream specifiers (`b:v`).
        let balanced = build_encoder_opts(spec.name, Quality::default(), None, ctx);
        assert!(balanced.get("b:v").is_none(), "{}: b:v emitted", spec.name);

        if !spec.quality_model.supports_numeric_quality() {
            assert!(validate_selection(spec.name, &EncoderConfig::default()).is_ok());
            let numeric_cfg = EncoderConfig {
                quality: Quality::Value(80),
                ..Default::default()
            };
            assert!(validate_selection(spec.name, &numeric_cfg).is_err());
            continue;
        }

        // Exact key-point parity: Value(25) == Fast, Value(50) == Balanced, Value(75) == High.
        for (q, preset) in [
            (25u8, QualityPreset::Fast),
            (50, QualityPreset::Balanced),
            (75, QualityPreset::High),
        ] {
            let p_opts = opts_map(&build_encoder_opts(
                spec.name,
                Quality::Preset(preset),
                None,
                ctx,
            ));
            let v_opts = opts_map(&build_encoder_opts(spec.name, Quality::Value(q), None, ctx));
            assert_eq!(
                p_opts.keys().collect::<Vec<_>>(),
                v_opts.keys().collect::<Vec<_>>(),
                "{} key mismatch at q={q}",
                spec.name
            );
            for (k, pv) in &p_opts {
                let vv = &v_opts[k];
                if let (Ok(pf), Ok(vf)) = (pv.parse::<f64>(), vv.parse::<f64>()) {
                    assert!(
                        (pf - vf).abs() < 1e-6,
                        "{} {k} at q={q}: {pv} vs {vv}",
                        spec.name
                    );
                } else {
                    assert_eq!(pv, vv, "{} {k} at q={q}", spec.name);
                }
            }
        }

        // Monotonicity across 0..=100 for quality metric and bitrates.
        let (metric_key, ascending) = match spec.quality_model {
            QualityModel::NvencVbr { .. } => ("cq", false),
            QualityModel::Qsv { .. } => ("global_quality", false),
            QualityModel::VideoToolbox { .. } => ("global_quality", true),
            QualityModel::VaapiQp {
                use_global_quality: true,
                ..
            } => ("global_quality", false),
            QualityModel::VaapiQp { .. } => ("qp", false),
            QualityModel::AmfCqp { .. } => ("qp_i", false),
            QualityModel::MediaFoundation { .. } => ("quality", true),
            QualityModel::SoftwareCrf { .. } | QualityModel::SoftwareAomCrf { .. } => {
                ("crf", false)
            }
            QualityModel::DriverDefault => unreachable!(),
        };
        let mut prev_metric: Option<f64> = None;
        let mut prev_maxrate: Option<u32> = None;
        let mut prev_b: Option<u32> = None;
        for q in 0..=100u8 {
            let o1080 = build_encoder_opts(spec.name, Quality::Value(q), None, ctx);
            let o4k = build_encoder_opts(spec.name, Quality::Value(q), None, ctx_4k);
            let metric: f64 = o1080.get(metric_key).expect(metric_key).parse().unwrap();
            assert_eq!(
                o1080.get(metric_key),
                o4k.get(metric_key),
                "{} metric must be resolution-invariant",
                spec.name
            );
            if let Some(prev) = prev_metric {
                if ascending {
                    assert!(metric >= prev, "{} q={q}: {metric} < {prev}", spec.name);
                } else {
                    assert!(metric <= prev, "{} q={q}: {metric} > {prev}", spec.name);
                }
            }
            prev_metric = Some(metric);
            if let Some(m) = o1080.get("maxrate") {
                let m1080 = parse_mbps(m);
                let m4k = parse_mbps(o4k.get("maxrate").unwrap());
                assert_eq!(m4k, m1080 * 4, "{} 4K maxrate scaling", spec.name);
                assert_eq!(parse_mbps(o1080.get("bufsize").unwrap()), m1080 * 2);
                assert!(prev_maxrate.is_none_or(|p| m1080 >= p));
                prev_maxrate = Some(m1080);
            }
            if let Some(b) = o1080.get("b")
                && b != "0"
            {
                let b1080 = parse_mbps(b);
                let b4k = parse_mbps(o4k.get("b").unwrap());
                assert_eq!(b4k, b1080 * 4, "{} 4K target bitrate scaling", spec.name);
                assert!(prev_b.is_none_or(|p| b1080 >= p));
                prev_b = Some(b1080);
            }
        }
    }

    // Resolution, sublinear FPS, and 10-bit HDR (1.20x) bitrate scaling anchors.
    assert_eq!(
        scale_bitrate_mbps(30, 1920, 1080, 30.0, BitDepth::Eight),
        30
    );
    assert_eq!(
        scale_bitrate_mbps(30, 2560, 1440, 30.0, BitDepth::Eight),
        53
    );
    assert_eq!(
        scale_bitrate_mbps(30, 3840, 2160, 30.0, BitDepth::Eight),
        120
    );
    assert_eq!(
        scale_bitrate_mbps(30, 7680, 4320, 30.0, BitDepth::Eight),
        240
    );
    assert_eq!(scale_bitrate_mbps(30, 640, 360, 30.0, BitDepth::Eight), 15);
    assert_eq!(scale_bitrate_mbps(1, 320, 240, 30.0, BitDepth::Eight), 1);
    assert_eq!(
        scale_bitrate_mbps(12, 1920, 1080, 60.0, BitDepth::Eight),
        18
    );
    assert_eq!(
        scale_bitrate_mbps(12, 1920, 1080, 24.0, BitDepth::Eight),
        11
    );
    assert_eq!(scale_bitrate_mbps(15, 1920, 1080, 30.0, BitDepth::Ten), 18);
    assert_eq!(scale_bitrate_mbps(22, 1920, 1080, 30.0, BitDepth::Ten), 26);

    // Hardware codec spot checks: NVENC AQ, libaom b=0 + row-mt, MF rate_control, VT progression above 75.
    let h264_nvenc = build_encoder_opts("h264_nvenc", Quality::default(), None, ctx);
    assert_eq!(h264_nvenc.get("rc"), Some("vbr"));
    assert_eq!(h264_nvenc.get("spatial-aq"), Some("1"));
    assert_eq!(h264_nvenc.get("temporal-aq"), Some("1"));
    let av1_nvenc = build_encoder_opts("av1_nvenc", Quality::default(), None, ctx);
    assert_eq!(av1_nvenc.get("temporal-aq"), None);
    let aom = build_encoder_opts("libaom-av1", Quality::default(), None, ctx);
    assert_eq!(aom.get("b"), Some("0"));
    assert_eq!(aom.get("row-mt"), Some("1"));
    let mf = build_encoder_opts("h264_mf", Quality::default(), None, ctx);
    assert_eq!(mf.get("rate_control"), Some("quality"));
    let vt75 = build_encoder_opts("hevc_videotoolbox", Quality::Value(75), None, ctx_4k);
    let vt85 = build_encoder_opts("hevc_videotoolbox", Quality::Value(85), None, ctx_4k);
    assert_eq!(vt75.get("global_quality"), Some("75"));
    assert_eq!(vt85.get("global_quality"), Some("81"));
    assert!(parse_mbps(vt85.get("maxrate").unwrap()) > parse_mbps(vt75.get("maxrate").unwrap()));
}

#[test]
fn bframes_live_mode_gop_and_preset_override() {
    let offline = EncodeContext::offline_1080p30();
    let live = EncodeContext {
        is_live: true,
        ..offline
    };
    let no_bf = EncodeContext {
        allow_b_frames: false,
        ..offline
    };

    for spec in ALL_ENCODERS {
        let off_opts = build_encoder_opts(spec.name, Quality::default(), None, offline);
        let live_opts = build_encoder_opts(spec.name, Quality::default(), None, live);
        let retry_opts = build_encoder_opts(spec.name, Quality::default(), None, no_bf);
        match spec.b_frames {
            BFramePolicy::Offline(n) => {
                assert_eq!(
                    off_opts.get("bf"),
                    Some(n.to_string().as_str()),
                    "{}",
                    spec.name
                );
                assert_eq!(live_opts.get("bf"), Some("0"), "{}", spec.name);
                assert_eq!(retry_opts.get("bf"), Some("0"), "{}", spec.name);
                assert!(spec.b_frames.can_retry_without_bf(true), "{}", spec.name);
                assert!(!spec.b_frames.can_retry_without_bf(false), "{}", spec.name);
            }
            BFramePolicy::OfflineCodecManaged => {
                assert!(spec.is_hardware(), "{}", spec.name);
                assert_eq!(off_opts.get("bf"), None, "{}", spec.name);
                assert_eq!(live_opts.get("bf"), Some("0"), "{}", spec.name);
                assert_eq!(retry_opts.get("bf"), Some("0"), "{}", spec.name);
                assert!(spec.b_frames.can_retry_without_bf(true), "{}", spec.name);
                assert!(!spec.b_frames.can_retry_without_bf(false), "{}", spec.name);
            }
            BFramePolicy::Disabled => {
                assert_eq!(off_opts.get("bf"), Some("0"), "{}", spec.name);
                assert_eq!(live_opts.get("bf"), Some("0"), "{}", spec.name);
                assert!(!spec.b_frames.can_retry_without_bf(true), "{}", spec.name);
            }
            BFramePolicy::CodecManaged => {
                assert!(!spec.is_hardware(), "{}", spec.name);
                assert_eq!(off_opts.get("bf"), None, "{}", spec.name);
                assert_eq!(live_opts.get("bf"), None, "{}", spec.name);
                assert_eq!(retry_opts.get("bf"), None, "{}", spec.name);
                assert!(!spec.b_frames.can_retry_without_bf(true), "{}", spec.name);
            }
        }
        if let Some(m) = live_opts.get("maxrate") {
            assert_eq!(
                live_opts.get("bufsize"),
                Some(m),
                "{} live bufsize == maxrate",
                spec.name
            );
        }
    }

    assert_eq!(default_gop_size(30.0), 60);
    assert_eq!(default_gop_size(29.97), 60);
    assert_eq!(default_gop_size(60.0), 120);
    assert_eq!(default_gop_size(0.0), 60);
    assert_eq!(default_gop_size(f64::NAN), 60);

    let overridden = build_encoder_opts("libx264", Quality::default(), Some("ultrafast"), offline);
    assert_eq!(overridden.get("preset"), Some("ultrafast"));

    // Apple VideoToolbox H.264 emits PTS < DTS packets with B-frames enabled, so it must
    // always emit bf=0; HEVC VideoToolbox keeps B-frames for regular MP4 and disables them
    // for live/fMP4 or explicit no-B-frame retries.
    assert_eq!(
        build_encoder_opts("h264_videotoolbox", Quality::default(), None, offline).get("bf"),
        Some("0")
    );
    assert_eq!(
        build_encoder_opts("h264_videotoolbox", Quality::default(), None, live).get("bf"),
        Some("0")
    );
    assert_eq!(
        build_encoder_opts("hevc_videotoolbox", Quality::default(), None, offline).get("bf"),
        Some("2")
    );
    assert_eq!(
        build_encoder_opts("hevc_videotoolbox", Quality::default(), None, live).get("bf"),
        Some("0")
    );
    assert_eq!(
        build_encoder_opts("hevc_videotoolbox", Quality::default(), None, no_bf).get("bf"),
        Some("0")
    );
}

#[test]
fn media_foundation_hw_encoding_and_videotoolbox_realtime_options() {
    let offline = EncodeContext::offline_1080p30();
    let live = EncodeContext {
        is_live: true,
        ..offline
    };
    let no_bf_offline = EncodeContext {
        allow_b_frames: false,
        ..offline
    };

    for name in ["h264_mf", "hevc_mf"] {
        for quality in [Quality::default(), Quality::Value(70)] {
            for ctx in [offline, live] {
                let opts = build_encoder_opts(name, quality, None, ctx);
                assert_eq!(
                    opts.get("hw_encoding"),
                    Some("1"),
                    "{name} missing hw_encoding=1"
                );
            }
        }
    }
    for name in ["av1_mf", "custom_mf"] {
        for quality in [Quality::default(), Quality::Value(60)] {
            assert_eq!(
                build_encoder_opts(name, quality, None, offline).get("hw_encoding"),
                Some("1"),
                "{name} ({quality:?}) missing hw_encoding=1"
            );
        }
    }

    for name in ["h264_videotoolbox", "hevc_videotoolbox"] {
        for quality in [Quality::default(), Quality::Value(70)] {
            assert_eq!(
                build_encoder_opts(name, quality, None, offline).get("realtime"),
                Some("0"),
                "{name} offline should set realtime=0"
            );
            assert_eq!(
                build_encoder_opts(name, quality, None, no_bf_offline).get("realtime"),
                Some("0"),
                "{name} offline bf-retry should keep realtime=0"
            );
            assert_eq!(
                build_encoder_opts(name, quality, None, live).get("realtime"),
                Some("1"),
                "{name} live should set realtime=1"
            );
        }
    }
    for quality in [Quality::default(), Quality::Value(60)] {
        assert_eq!(
            build_encoder_opts("custom_videotoolbox", quality, None, offline).get("realtime"),
            Some("0")
        );
        assert_eq!(
            build_encoder_opts("custom_videotoolbox", quality, None, live).get("realtime"),
            Some("1")
        );
    }
}

#[test]
fn main10_staging_options_and_flv_rtmp_guards() {
    let expected = [
        ("hevc_nvenc", Pixel::P010LE, Pixel::P010LE),
        ("hevc_qsv", Pixel::P010LE, Pixel::P010LE),
        ("hevc_videotoolbox", Pixel::P010LE, Pixel::P010LE),
        ("hevc_amf", Pixel::P010LE, Pixel::P010LE),
        ("hevc_vaapi", Pixel::VAAPI, Pixel::P010LE),
        ("libx265", Pixel::YUV420P10LE, Pixel::YUV420P10LE),
    ];
    let hevc_budget = CodecBitrateBudget::for_codec(Codec::HEVC);
    let actual: Vec<_> = ALL_ENCODERS
        .iter()
        .filter_map(|spec| {
            let staging = spec.staging_for(BitDepth::Ten)?;
            let opts = build_encoder_opts(
                spec.name,
                Quality::default(),
                None,
                EncodeContext {
                    bit_depth: BitDepth::Ten,
                    ..EncodeContext::offline_1080p30()
                },
            );
            assert_eq!(opts.get("profile"), Some("main10"), "{}", spec.name);
            if let Some(maxrate) = opts.get("maxrate") {
                let expected_max = scale_bitrate_mbps(
                    hevc_budget.tier(QualityPreset::Balanced).1,
                    1920,
                    1080,
                    30.0,
                    BitDepth::Ten,
                );
                assert_eq!(parse_mbps(maxrate), expected_max, "{}", spec.name);
            }
            Some((
                spec.name,
                staging.encoder_pixel_format(),
                staging.staging_pixel_format(),
            ))
        })
        .collect();
    assert_eq!(actual, expected);

    // Reject non-HEVC codecs, non-Main10 encoders, FLV, and RTMP without touching existing files.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("keep.mp4");
    std::fs::write(&path, b"keep").unwrap();
    let ten = EncoderConfig {
        bit_depth: BitDepth::Ten,
        ..Default::default()
    };
    let check_err = |p: &Path, cfg: &EncoderConfig, needle: &str| {
        assert!(
            matches!(
                VideoEncoder::new(p, 256, 128, (30, 1).into(), cfg),
                Err(EncodeError::InvalidConfig(msg)) if msg.contains(needle)
            ),
            "expected {needle:?} for {cfg:?}"
        );
    };
    for codec in [Codec::H264, Codec::AV1] {
        check_err(
            &path,
            &EncoderConfig {
                codec: Some(codec),
                ..ten.clone()
            },
            "requires HEVC Main 10",
        );
    }
    for name in ["libx264", "hevc_mf", "hevc_v4l2m2m", "custom_hevc"] {
        check_err(
            &path,
            &EncoderConfig {
                encoder_name: Some(name.into()),
                ..ten.clone()
            },
            name,
        );
    }
    check_err(
        &path,
        &EncoderConfig {
            container: Container::Flv,
            ..ten.clone()
        },
        "FLV or RTMP",
    );
    check_err(
        &path,
        &EncoderConfig {
            stream_url: Some("rtmps://localhost/live".into()),
            ..ten.clone()
        },
        "FLV or RTMP",
    );
    check_err(Path::new("rtmps://localhost/live"), &ten, "FLV or RTMP");
    assert_eq!(std::fs::read(&path).unwrap(), b"keep");
}

#[test]
fn custom_suffix_fallbacks_device_validation_and_container_policy() {
    let ctx = EncodeContext::offline_1080p30();
    for (name, key) in [
        ("custom_nvenc", "cq"),
        ("custom_qsv", "global_quality"),
        ("custom_vaapi", "qp"),
        ("custom_amf", "qp_i"),
        ("custom_videotoolbox", "global_quality"),
        ("custom_mf", "quality"),
    ] {
        let cfg = EncoderConfig {
            quality: Quality::Value(60),
            ..Default::default()
        };
        validate_selection(name, &cfg).unwrap();
        let opts = build_encoder_opts(name, Quality::Value(60), None, ctx);
        assert!(opts.get(key).is_some(), "{name} missing {key}");
        assert_eq!(opts.get("bf"), Some("0"), "{name} fallback bf");
    }
    assert!(
        validate_selection(
            "libopenh264",
            &EncoderConfig {
                quality: Quality::Value(80),
                ..Default::default()
            }
        )
        .is_err()
    );

    // Device validation.
    let with_dev = |d: &str| EncoderConfig {
        device: Some(d.into()),
        ..Default::default()
    };
    assert!(validate_selection("h264_nvenc", &with_dev("0")).is_ok());
    assert!(validate_selection("h264_nvenc", &with_dev("gpu0")).is_err());
    assert!(validate_selection("h264_vaapi", &with_dev("/dev/dri/renderD128")).is_ok());
    assert!(validate_selection("h264_vaapi", &with_dev("")).is_err());
    assert!(validate_selection("libx264", &with_dev("0")).is_err());

    // ContainerPolicy movflags (no faststart!) & hvc1 tag.
    let untagged = OutputColor::default();
    let tagged = OutputColor {
        metadata: ColorMetadata {
            space: Some(ffmpeg::color::Space::BT709),
            ..Default::default()
        },
        full_range: Some(false),
        rgba_matrix: None,
    };
    for (container, muxer, isobmff, frag) in [
        (Container::Mp4, "mp4", true, false),
        (Container::Mp4Fragmented, "mp4", true, true),
        (Container::Mov, "mov", true, false),
        (Container::Mkv, "matroska", false, false),
        (Container::Flv, "flv", false, false),
    ] {
        let p = ContainerPolicy::for_container(container);
        assert_eq!((p.muxer_name(), p.is_fragmented()), (muxer, frag));
        let exp_untagged = frag.then_some("empty_moov+frag_keyframe");
        let exp_tagged = match (frag, isobmff) {
            (true, true) => Some("empty_moov+frag_keyframe+write_colr"),
            (false, true) => Some("write_colr"),
            _ => None,
        };
        assert_eq!(p.muxer_options(untagged).get("movflags"), exp_untagged);
        assert_eq!(p.muxer_options(tagged).get("movflags"), exp_tagged);
        assert!(p.movflags(tagged).is_none_or(|f| !f.contains("faststart")));
        assert_eq!(
            p.codec_tag(codec::Id::HEVC, true),
            isobmff.then_some(HVC1_CODEC_TAG)
        );
        assert_eq!(p.codec_tag(codec::Id::HEVC, false), None);
        assert_eq!(p.codec_tag(codec::Id::H264, true), None);
    }
}
