//! Table-driven matrix tests over the declarative `ALL_ENCODERS` catalog,
//! `QualityModel`, `StagingMode`, and `ContainerPolicy`.

use std::collections::{BTreeMap, HashSet};

use super::super::catalog::{
    ALL_ENCODERS, BFramePolicy, CodecBitrateBudget, EncoderFamily, QualityModel, StagingMode,
    find_encoder_spec, specs_for_codec, vaapi_peer_encoder, validate_selection,
};
use super::super::container::{ContainerPolicy, HVC1_CODEC_TAG, OutputColor};
use super::super::options::{
    EncodeContext, default_gop_size, interpolate_bitrate_mbps, interpolate_quality,
    scale_bitrate_mbps,
};
use super::super::{Codec, Container, EncoderConfig, Pixel, Quality};
use super::build_encoder_opts;
use crate::ffmpeg::ColorMetadata;
use crate::output::{BitDepth, QualityPreset};
use ffmpeg_next as ffmpeg;

fn opts_map(dict: &ffmpeg::Dictionary<'_>) -> BTreeMap<String, String> {
    dict.iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn expected_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

#[test]
fn catalog_invariants_unique_names_codec_coverage_and_hw_before_sw() {
    let mut seen = HashSet::new();
    for spec in ALL_ENCODERS {
        assert!(
            seen.insert(spec.name),
            "duplicate encoder name in ALL_ENCODERS: {}",
            spec.name
        );
        assert_eq!(
            find_encoder_spec(spec.name),
            Some(spec),
            "find_encoder_spec mismatch for {}",
            spec.name
        );
    }
    assert_eq!(find_encoder_spec("nonexistent_encoder"), None);

    for codec in [Codec::H264, Codec::HEVC, Codec::AV1] {
        let specs: Vec<_> = specs_for_codec(codec).collect();
        assert!(
            !specs.is_empty(),
            "codec {codec:?} must have at least one encoder spec"
        );
        assert!(
            specs.iter().any(|s| s.is_hardware()),
            "codec {codec:?} must include hardware encoders"
        );
        assert!(
            specs.iter().any(|s| !s.is_hardware()),
            "codec {codec:?} must include software fallback encoders"
        );

        let mut saw_software = false;
        for spec in &specs {
            if !spec.is_hardware() {
                saw_software = true;
            } else {
                assert!(
                    !saw_software,
                    "hardware encoder {} appears after software encoder in {codec:?}",
                    spec.name
                );
            }
        }
    }

    // Preserve exact candidate preference order for each codec.
    assert_eq!(
        specs_for_codec(Codec::H264)
            .map(|s| s.name)
            .collect::<Vec<_>>(),
        vec![
            "h264_nvenc",
            "h264_qsv",
            "h264_videotoolbox",
            "h264_amf",
            "h264_vaapi",
            "h264_v4l2m2m",
            "h264_mediacodec",
            "h264_mf",
            "libx264",
        ]
    );
    assert_eq!(
        specs_for_codec(Codec::HEVC)
            .map(|s| s.name)
            .collect::<Vec<_>>(),
        vec![
            "hevc_nvenc",
            "hevc_qsv",
            "hevc_videotoolbox",
            "hevc_amf",
            "hevc_vaapi",
            "hevc_v4l2m2m",
            "hevc_mediacodec",
            "hevc_mf",
            "libx265",
        ]
    );
    assert_eq!(
        specs_for_codec(Codec::AV1)
            .map(|s| s.name)
            .collect::<Vec<_>>(),
        vec![
            "av1_nvenc",
            "av1_qsv",
            "av1_amf",
            "av1_vaapi",
            "libsvtav1",
            "libaom-av1",
        ]
    );

    // Linux QSV -> VAAPI peer mapping covers every QSV encoder in the catalog.
    for spec in ALL_ENCODERS {
        if spec.family == EncoderFamily::Qsv {
            let peer = vaapi_peer_encoder(spec.name)
                .unwrap_or_else(|| panic!("missing VAAPI peer for QSV encoder {}", spec.name));
            let peer_spec = find_encoder_spec(peer).expect("VAAPI peer must exist in ALL_ENCODERS");
            assert_eq!(peer_spec.family, EncoderFamily::Vaapi);
            assert_eq!(peer_spec.codec, spec.codec);
        } else {
            assert_eq!(vaapi_peer_encoder(spec.name), None);
        }
    }
}

#[test]
fn staging_mode_invariants_across_all_encoders() {
    for spec in ALL_ENCODERS {
        match spec.family {
            EncoderFamily::Vaapi => {
                assert_eq!(
                    spec.staging,
                    StagingMode::VaapiSurface(BitDepth::Eight),
                    "{} must use VaapiSurface staging",
                    spec.name
                );
                assert_eq!(spec.staging.encoder_pixel_format(), Pixel::VAAPI);
                assert_eq!(spec.staging.staging_pixel_format(), Pixel::NV12);
                assert!(spec.staging.uses_vaapi_upload());
            }
            EncoderFamily::Software => {
                assert_eq!(
                    spec.staging,
                    StagingMode::Yuv420p,
                    "{} must use Yuv420p staging",
                    spec.name
                );
                assert_eq!(spec.staging.encoder_pixel_format(), Pixel::YUV420P);
                assert_eq!(spec.staging.staging_pixel_format(), Pixel::YUV420P);
                assert!(!spec.staging.uses_vaapi_upload());
            }
            _ => {
                assert_eq!(
                    spec.staging,
                    StagingMode::Nv12,
                    "{} must use Nv12 staging",
                    spec.name
                );
                assert_eq!(spec.staging.encoder_pixel_format(), Pixel::NV12);
                assert_eq!(spec.staging.staging_pixel_format(), Pixel::NV12);
                assert!(!spec.staging.uses_vaapi_upload());
            }
        }
    }
}

#[test]
fn all_encoders_options_and_selection_matrix() {
    let presets = [
        QualityPreset::Fast,
        QualityPreset::Balanced,
        QualityPreset::High,
    ];
    let resolutions = [(1920u32, 1080u32), (3840u32, 2160u32)];
    let numeric_qualities = [0u8, 25, 50, 75, 100];

    for spec in ALL_ENCODERS {
        // Every spec must accept preset qualities and produce well-formed options at 1080p and 4K.
        for preset in presets {
            let cfg = EncoderConfig {
                quality: Quality::Preset(preset),
                ..Default::default()
            };
            validate_selection(spec.name, &cfg).unwrap_or_else(|e| {
                panic!("{} rejected preset {preset:?}: {e}", spec.name);
            });

            for (w, h) in resolutions {
                let opts = build_encoder_opts(spec.name, Quality::Preset(preset), None, w, h);
                assert!(
                    opts.get("b:v").is_none(),
                    "{}: must not emit CLI option b:v",
                    spec.name
                );
                if spec.quality_model.supports_numeric_quality() {
                    assert!(
                        opts.iter().next().is_some(),
                        "{}: expected non-empty options for {preset:?} @ {w}x{h}",
                        spec.name
                    );
                } else {
                    assert_eq!(
                        opts_map(&opts),
                        expected_map(&[("bf", "0")]),
                        "{}: DriverDefault spec must emit only bf=0",
                        spec.name
                    );
                }

                // Explicit preset override always sets `preset`.
                let overridden = build_encoder_opts(
                    spec.name,
                    Quality::Preset(preset),
                    Some("custom_preset"),
                    w,
                    h,
                );
                assert_eq!(overridden.get("preset"), Some("custom_preset"));
            }
        }

        // Numeric quality support matches `QualityModel::supports_numeric_quality()`.
        for q in numeric_qualities {
            let cfg = EncoderConfig {
                quality: Quality::Value(q),
                ..Default::default()
            };
            if spec.quality_model.supports_numeric_quality() {
                validate_selection(spec.name, &cfg).unwrap_or_else(|e| {
                    panic!("{} rejected numeric quality {q}: {e}", spec.name);
                });
                for (w, h) in resolutions {
                    let opts = build_encoder_opts(spec.name, Quality::Value(q), None, w, h);
                    assert!(
                        opts.iter().next().is_some(),
                        "{}: expected non-empty options for q={q} @ {w}x{h}",
                        spec.name
                    );
                    assert!(opts.get("b:v").is_none());
                }
            } else {
                assert!(
                    validate_selection(spec.name, &cfg).is_err(),
                    "{}: must reject Quality::Value({q})",
                    spec.name
                );
            }
        }

        // Device selection rules per family.
        let nvenc_dev = EncoderConfig {
            device: Some("0".into()),
            ..Default::default()
        };
        let vaapi_dev = EncoderConfig {
            device: Some("/dev/dri/renderD128".into()),
            ..Default::default()
        };
        let empty_dev = EncoderConfig {
            device: Some(String::new()),
            ..Default::default()
        };
        let nul_dev = EncoderConfig {
            device: Some("0\0".into()),
            ..Default::default()
        };

        assert!(validate_selection(spec.name, &empty_dev).is_err());
        assert!(validate_selection(spec.name, &nul_dev).is_err());

        match spec.family {
            EncoderFamily::Nvenc => {
                assert!(validate_selection(spec.name, &nvenc_dev).is_ok());
                assert!(validate_selection(spec.name, &vaapi_dev).is_err());
            }
            EncoderFamily::Vaapi => {
                assert!(validate_selection(spec.name, &vaapi_dev).is_ok());
                assert!(validate_selection(spec.name, &nvenc_dev).is_ok());
            }
            _ => {
                assert!(validate_selection(spec.name, &nvenc_dev).is_err());
                assert!(validate_selection(spec.name, &vaapi_dev).is_err());
            }
        }
    }
}

#[test]
fn custom_non_catalog_encoder_suffix_fallbacks_preserve_behavior() {
    // Suffix-based numeric quality and device validation for custom user-supplied names.
    for (name, key, expected_q50) in [
        ("vp9_nvenc", "cq", "23.00"),
        ("vp9_qsv", "global_quality", "23"),
        ("vp9_vaapi", "qp", "23"),
        ("vp9_amf", "qp_i", "23"),
        ("custom_videotoolbox", "global_quality", "60"),
        ("av1_mf", "quality", "75"),
    ] {
        assert!(find_encoder_spec(name).is_none());
        let cfg = EncoderConfig {
            quality: Quality::Value(50),
            ..Default::default()
        };
        validate_selection(name, &cfg).unwrap();

        let preset_opts = build_encoder_opts(
            name,
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080,
        );
        assert_eq!(opts_map(&preset_opts), expected_map(&[("bf", "0")]));

        let num_opts = build_encoder_opts(name, Quality::Value(50), None, 1920, 1080);
        assert_eq!(num_opts.get(key), Some(expected_q50), "{name}");
        assert_eq!(num_opts.get("bf"), Some("0"), "{name}");
    }

    // Custom AMF sets both qp_i and qp_p.
    let amf = build_encoder_opts("vp9_amf", Quality::Value(50), None, 1920, 1080);
    assert_eq!(amf.get("qp_i"), Some("23"));
    assert_eq!(amf.get("qp_p"), Some("23"));

    // Custom MediaFoundation sets rate_control=quality alongside quality.
    let mf = build_encoder_opts("av1_mf", Quality::Value(50), None, 1920, 1080);
    assert_eq!(mf.get("rate_control"), Some("quality"));
    assert_eq!(mf.get("quality"), Some("75"));

    // Custom VideoToolbox uses HEVC budget when name starts with `hevc_`.
    let vt_q = interpolate_quality(75, 50.0, 60.0, 75.0, 30.0, 90.0).round() as u8;
    let hevc_budget = CodecBitrateBudget::for_codec(Codec::HEVC);
    let vt_maxrate = interpolate_bitrate_mbps(
        75,
        hevc_budget.fast.1,
        hevc_budget.balanced.1,
        hevc_budget.high.1,
    );
    let custom_hevc_vt = build_encoder_opts(
        "hevc_custom_videotoolbox",
        Quality::Value(75),
        None,
        1920,
        1080,
    );
    assert_eq!(
        custom_hevc_vt.get("global_quality"),
        Some(vt_q.to_string().as_str())
    );
    assert_eq!(
        custom_hevc_vt.get("maxrate"),
        Some(format!("{vt_maxrate}M").as_str())
    );
    assert_eq!(
        custom_hevc_vt.get("bufsize"),
        Some(format!("{}M", vt_maxrate * 2).as_str())
    );

    // Custom NVENC / VAAPI device selection works via suffix fallback.
    assert!(
        validate_selection(
            "vp9_nvenc",
            &EncoderConfig {
                device: Some("1".into()),
                ..Default::default()
            }
        )
        .is_ok()
    );
    assert!(
        validate_selection(
            "vp9_vaapi",
            &EncoderConfig {
                device: Some("/dev/dri/renderD129".into()),
                ..Default::default()
            }
        )
        .is_ok()
    );
}

#[test]
fn representative_encoder_options_exact_parity() {
    // 1. h264_nvenc: preset + profile + spatial/temporal AQ + VBV bufsize + offline bf=2 + 4K scaling
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_nvenc",
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("preset", "p4"),
            ("tune", "hq"),
            ("rc", "vbr"),
            ("cq", "23"),
            ("b", "12M"),
            ("maxrate", "18M"),
            ("bufsize", "36M"),
            ("profile", "high"),
            ("spatial-aq", "1"),
            ("temporal-aq", "1"),
            ("bf", "2"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_nvenc",
            Quality::Value(75),
            None,
            3840,
            2160
        )),
        expected_map(&[
            ("preset", "p5"),
            ("tune", "hq"),
            ("rc", "vbr"),
            ("cq", "19.00"),
            ("b", "80M"),
            ("maxrate", "120M"),
            ("bufsize", "240M"),
            ("profile", "high"),
            ("spatial-aq", "1"),
            ("temporal-aq", "1"),
            ("bf", "2"),
        ])
    );

    // 2. hevc_nvenc: main profile + lower ceilings + AQ + offline bf=2
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_nvenc",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("preset", "p5"),
            ("tune", "hq"),
            ("rc", "vbr"),
            ("cq", "19"),
            ("b", "15M"),
            ("maxrate", "22M"),
            ("bufsize", "44M"),
            ("profile", "main"),
            ("spatial-aq", "1"),
            ("temporal-aq", "1"),
            ("bf", "2"),
        ])
    );

    // 3. av1_nvenc: spatial-aq=1, codec-managed B-frames (no bf), no profile or temporal-aq
    assert_eq!(
        opts_map(&build_encoder_opts(
            "av1_nvenc",
            Quality::Preset(QualityPreset::Fast),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("preset", "p3"),
            ("tune", "hq"),
            ("rc", "vbr"),
            ("cq", "32"),
            ("b", "5M"),
            ("maxrate", "8M"),
            ("bufsize", "16M"),
            ("spatial-aq", "1"),
        ])
    );
    let av1_nvenc_num = build_encoder_opts("av1_nvenc", Quality::Value(50), None, 1920, 1080);
    assert_eq!(av1_nvenc_num.get("cq"), Some("27.00"));
    assert_eq!(av1_nvenc_num.get("profile"), None);
    assert_eq!(av1_nvenc_num.get("spatial-aq"), Some("1"));
    assert_eq!(av1_nvenc_num.get("temporal-aq"), None);
    assert_eq!(av1_nvenc_num.get("bf"), None);

    // 4. h264_videotoolbox & hevc_videotoolbox: aligned High=75 + bufsize + offline bf=2
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_videotoolbox",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("global_quality", "75"),
            ("maxrate", "30M"),
            ("bufsize", "60M"),
            ("profile", "high"),
            ("bf", "2"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_videotoolbox",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("global_quality", "75"),
            ("maxrate", "22M"),
            ("bufsize", "44M"),
            ("profile", "main"),
            ("bf", "2"),
        ])
    );

    // 5. QSV: per-tier speed presets, scaled maxrate/bufsize, offline bf=2 for H.264/HEVC, codec-managed for AV1
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_qsv",
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("preset", "medium"),
            ("global_quality", "23"),
            ("maxrate", "18M"),
            ("bufsize", "36M"),
            ("profile", "high"),
            ("bf", "2"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_qsv",
            Quality::Value(50),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("preset", "medium"),
            ("global_quality", "23"),
            ("maxrate", "18M"),
            ("bufsize", "36M"),
            ("profile", "high"),
            ("bf", "2"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_qsv",
            Quality::Preset(QualityPreset::Fast),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("preset", "veryfast"),
            ("global_quality", "28"),
            ("maxrate", "10M"),
            ("bufsize", "20M"),
            ("bf", "2"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "av1_qsv",
            Quality::Preset(QualityPreset::Fast),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("preset", "veryfast"),
            ("global_quality", "32"),
            ("maxrate", "8M"),
            ("bufsize", "16M"),
        ])
    );

    // 6. VAAPI: H.264/HEVC use qp + bf=0; AV1 uses rc_mode=CQP + global_quality + codec-managed B-frames
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_vaapi",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[("qp", "19"), ("profile", "high"), ("bf", "0")])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_vaapi",
            Quality::Value(50),
            None,
            1920,
            1080
        )),
        expected_map(&[("qp", "23"), ("profile", "high"), ("bf", "0")])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_vaapi",
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080
        )),
        expected_map(&[("qp", "23"), ("bf", "0")])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "av1_vaapi",
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080
        )),
        expected_map(&[("rc_mode", "CQP"), ("global_quality", "120")])
    );

    // 7. AMF: aligned QP ladder (28/23/19 for H.264/HEVC, 32/27/22 for AV1) + bf=0 (H.264/HEVC)
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_amf",
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("quality", "balanced"),
            ("qp_i", "23"),
            ("qp_p", "23"),
            ("rc", "cqp"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_amf",
            Quality::Value(50),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("quality", "balanced"),
            ("qp_i", "23"),
            ("qp_p", "23"),
            ("rc", "cqp"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "av1_amf",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("quality", "quality"),
            ("qp_i", "22"),
            ("qp_p", "22"),
            ("rc", "cqp"),
        ])
    );

    // 8. h264_v4l2m2m: driver defaults + explicit bf=0
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_v4l2m2m",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[("bf", "0")])
    );

    // 9. libx264: differentiated preset ladder (veryfast/faster/fast), unified numeric curve, offline bf=2
    // (ignoring optional Tegra `threads`)
    for (quality, expected_preset, expected_crf) in [
        (Quality::Preset(QualityPreset::Fast), "veryfast", "26"),
        (Quality::Preset(QualityPreset::Balanced), "faster", "23"),
        (Quality::Preset(QualityPreset::High), "fast", "19"),
        (Quality::Value(25), "veryfast", "26.00"),
        (Quality::Value(50), "faster", "23.00"),
        (Quality::Value(75), "fast", "19.00"),
    ] {
        let mut x264 = opts_map(&build_encoder_opts("libx264", quality, None, 1920, 1080));
        x264.remove("threads");
        assert_eq!(
            x264,
            expected_map(&[
                ("preset", expected_preset),
                ("crf", expected_crf),
                ("profile", "high"),
                ("bf", "2"),
            ]),
            "libx264 {quality:?}"
        );
    }

    // 9b. h264_mf & hevc_mf: rate_control=quality + AVEncCommonQuality + scaled b + bf=0
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Preset(QualityPreset::Fast),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("rate_control", "quality"),
            ("quality", "60"),
            ("b", "8M"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("rate_control", "quality"),
            ("quality", "75"),
            ("b", "12M"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Preset(QualityPreset::High),
            None,
            3840,
            2160
        )),
        expected_map(&[
            ("rate_control", "quality"),
            ("quality", "85"),
            ("b", "80M"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_mf",
            Quality::Preset(QualityPreset::Fast),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("rate_control", "quality"),
            ("quality", "60"),
            ("b", "6M"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_mf",
            Quality::Preset(QualityPreset::Balanced),
            None,
            3840,
            2160
        )),
        expected_map(&[
            ("rate_control", "quality"),
            ("quality", "75"),
            ("b", "36M"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_mf",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("rate_control", "quality"),
            ("quality", "85"),
            ("b", "15M"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Value(0),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("rate_control", "quality"),
            ("quality", "45"),
            ("b", "4M"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Value(50),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("rate_control", "quality"),
            ("quality", "75"),
            ("b", "12M"),
            ("bf", "0"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_mf",
            Quality::Value(100),
            None,
            3840,
            2160
        )),
        expected_map(&[
            ("rate_control", "quality"),
            ("quality", "95"),
            ("b", "120M"),
            ("bf", "0"),
        ])
    );

    // 10. libx265: decimal crf formatting + profile=main + offline bf=2
    assert_eq!(
        opts_map(&build_encoder_opts(
            "libx265",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("preset", "medium"),
            ("crf", "21"),
            ("profile", "main"),
            ("bf", "2"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "libx265",
            Quality::Value(25),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("preset", "veryfast"),
            ("crf", "28.00"),
            ("profile", "main"),
            ("bf", "2"),
        ])
    );

    // 11. libsvtav1: integer crf formatting, no profile, codec-managed B-frames
    assert_eq!(
        opts_map(&build_encoder_opts(
            "libsvtav1",
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080
        )),
        expected_map(&[("preset", "7"), ("crf", "30")])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "libsvtav1",
            Quality::Value(50),
            None,
            1920,
            1080
        )),
        expected_map(&[("preset", "7"), ("crf", "30")])
    );

    // 12. libaom-av1: b=0 + crf + cpu-used + row-mt=1, integer crf formatting, codec-managed B-frames
    assert_eq!(
        opts_map(&build_encoder_opts(
            "libaom-av1",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("b", "0"),
            ("crf", "25"),
            ("cpu-used", "4"),
            ("row-mt", "1"),
        ])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "libaom-av1",
            Quality::Value(50),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("b", "0"),
            ("crf", "30"),
            ("cpu-used", "6"),
            ("row-mt", "1"),
        ])
    );
}

#[test]
fn preset_numeric_parity_bframes_gop_and_delivery_modes() {
    let parse_f64 = |v: &str| v.parse::<f64>().expect("numeric option value");

    // 1. Default offline GOP is 2 seconds rounded, floored at 1.
    assert_eq!(default_gop_size(24.0), 48);
    assert_eq!(default_gop_size(29.97), 60);
    assert_eq!(default_gop_size(30.0), 60);
    assert_eq!(default_gop_size(60.0), 120);
    assert_eq!(default_gop_size(0.0), 60);
    assert_eq!(default_gop_size(f64::NAN), 60);

    for spec in ALL_ENCODERS {
        let offline_ctx = EncodeContext::offline_1080p30();
        let live_ctx = EncodeContext {
            is_live: true,
            ..offline_ctx
        };
        let retry_ctx = EncodeContext {
            allow_b_frames: false,
            ..offline_ctx
        };

        // 2. BFramePolicy matches offline vs live vs hardware-retry rules.
        let offline_opts = super::super::options::build_encoder_opts(
            spec.name,
            Quality::Preset(QualityPreset::Balanced),
            None,
            offline_ctx,
        );
        let live_opts = super::super::options::build_encoder_opts(
            spec.name,
            Quality::Preset(QualityPreset::Balanced),
            None,
            live_ctx,
        );
        let retry_opts = super::super::options::build_encoder_opts(
            spec.name,
            Quality::Preset(QualityPreset::Balanced),
            None,
            retry_ctx,
        );

        match spec.b_frames {
            BFramePolicy::Offline(n) => {
                assert_eq!(
                    offline_opts.get("bf"),
                    Some(n.to_string().as_str()),
                    "{}: offline bf",
                    spec.name
                );
                assert_eq!(live_opts.get("bf"), Some("0"), "{}: live bf", spec.name);
                assert_eq!(retry_opts.get("bf"), Some("0"), "{}: retry bf", spec.name);
            }
            BFramePolicy::Disabled => {
                assert_eq!(
                    offline_opts.get("bf"),
                    Some("0"),
                    "{}: disabled offline bf",
                    spec.name
                );
                assert_eq!(
                    live_opts.get("bf"),
                    Some("0"),
                    "{}: disabled live bf",
                    spec.name
                );
            }
            BFramePolicy::CodecManaged => {
                assert_eq!(offline_opts.get("bf"), None, "{}: av1 offline", spec.name);
                assert_eq!(live_opts.get("bf"), None, "{}: av1 live", spec.name);
            }
        }

        // 3. VBV bufsize is 2x maxrate offline and 1x maxrate live whenever maxrate is set.
        if let Some(maxrate) = offline_opts.get("maxrate") {
            let max_mbps: u32 = maxrate.strip_suffix('M').unwrap().parse().unwrap();
            assert_eq!(
                offline_opts.get("bufsize"),
                Some(format!("{}M", max_mbps * 2).as_str()),
                "{}: offline bufsize",
                spec.name
            );
            assert_eq!(
                live_opts.get("bufsize"),
                Some(format!("{max_mbps}M").as_str()),
                "{}: live bufsize",
                spec.name
            );
        }

        if !spec.quality_model.supports_numeric_quality() {
            continue;
        }

        // 4. Value(25/50/75) matches Fast/Balanced/High on the primary quality knob and bitrates.
        let primary_key = match spec.quality_model {
            QualityModel::NvencVbr { .. } => "cq",
            QualityModel::Qsv { .. } | QualityModel::VideoToolbox { .. } => "global_quality",
            QualityModel::VaapiQp {
                use_global_quality: true,
                ..
            } => "global_quality",
            QualityModel::VaapiQp {
                use_global_quality: false,
                ..
            } => "qp",
            QualityModel::AmfCqp { .. } => "qp_i",
            QualityModel::MediaFoundation { .. } => "quality",
            QualityModel::SoftwareCrf { .. } | QualityModel::SoftwareAomCrf { .. } => "crf",
            QualityModel::DriverDefault => unreachable!(),
        };

        for (preset, q) in [
            (QualityPreset::Fast, 25u8),
            (QualityPreset::Balanced, 50),
            (QualityPreset::High, 75),
        ] {
            let p_opts = build_encoder_opts(spec.name, Quality::Preset(preset), None, 1920, 1080);
            let n_opts = build_encoder_opts(spec.name, Quality::Value(q), None, 1920, 1080);
            assert_eq!(
                parse_f64(p_opts.get(primary_key).unwrap()),
                parse_f64(n_opts.get(primary_key).unwrap()),
                "{}: Value({q}) must match {preset:?} on {primary_key}",
                spec.name
            );
            assert_eq!(
                p_opts.get("b"),
                n_opts.get("b"),
                "{}: Value({q}) must match {preset:?} on b",
                spec.name
            );
            assert_eq!(
                p_opts.get("maxrate"),
                n_opts.get("maxrate"),
                "{}: Value({q}) must match {preset:?} on maxrate",
                spec.name
            );
        }

        // 5. Monotonicity across 0..=100.
        let ascending = matches!(
            spec.quality_model,
            QualityModel::VideoToolbox { .. } | QualityModel::MediaFoundation { .. }
        );
        let mut prev: Option<f64> = None;
        for q in 0..=100u8 {
            let val = parse_f64(
                build_encoder_opts(spec.name, Quality::Value(q), None, 1920, 1080)
                    .get(primary_key)
                    .unwrap(),
            );
            if let Some(p) = prev {
                if ascending {
                    assert!(
                        val >= p,
                        "{}: non-monotonic ascending {primary_key} at q={q}: {val} < {p}",
                        spec.name
                    );
                } else {
                    assert!(
                        val <= p,
                        "{}: non-monotonic descending {primary_key} at q={q}: {val} > {p}",
                        spec.name
                    );
                }
            }
            prev = Some(val);
        }
    }

    // 6. FPS scaling increases bitrate ceilings monotonically (24 < 30 < 60 fps).
    let maxrate_at = |fps: f64| -> u32 {
        super::super::options::build_encoder_opts(
            "h264_nvenc",
            Quality::Preset(QualityPreset::Balanced),
            None,
            EncodeContext {
                fps,
                ..EncodeContext::offline_1080p30()
            },
        )
        .get("maxrate")
        .unwrap()
        .strip_suffix('M')
        .unwrap()
        .parse()
        .unwrap()
    };
    assert!(maxrate_at(24.0) < maxrate_at(30.0));
    assert!(maxrate_at(30.0) < maxrate_at(60.0));
}

#[test]
fn container_policy_matrix_across_containers_codecs_and_color_modes() {
    let sdr_untagged = OutputColor::default();
    let sdr_rendered = OutputColor {
        metadata: ColorMetadata {
            primaries: None,
            transfer: None,
            space: Some(ffmpeg::color::Space::BT709),
        },
        full_range: Some(false),
        rgba_matrix: Some(reco_core::render::color::YuvMatrix::Bt709),
    };
    let hdr_pq = OutputColor {
        metadata: ColorMetadata {
            primaries: Some(ffmpeg::color::Primaries::BT2020),
            transfer: Some(ffmpeg::color::TransferCharacteristic::SMPTE2084),
            space: Some(ffmpeg::color::Space::BT2020NCL),
        },
        full_range: Some(false),
        rgba_matrix: Some(reco_core::render::color::YuvMatrix::Bt709),
    };

    assert!(!sdr_untagged.has_tags());
    assert!(sdr_rendered.has_tags());
    assert!(hdr_pq.has_tags());

    let containers = [
        (Container::Mp4, "mp4", true, false),
        (Container::Mp4Fragmented, "mp4", true, true),
        (Container::Mov, "mov", true, false),
        (Container::Mkv, "matroska", false, false),
        (Container::Flv, "flv", false, false),
    ];

    let color_cases = [
        ("sdr_untagged", sdr_untagged),
        ("sdr_rendered", sdr_rendered),
        ("hdr_pq", hdr_pq),
    ];

    for (container, expected_muxer, expected_isobmff, expected_fragmented) in containers {
        let policy = ContainerPolicy::for_container(container);
        assert_eq!(policy.muxer_name(), expected_muxer);
        assert_eq!(policy.is_isobmff(), expected_isobmff);
        assert_eq!(policy.is_fragmented(), expected_fragmented);

        for (color_label, color) in color_cases {
            let expected_movflags = match (container, color.has_tags()) {
                (Container::Mp4 | Container::Mov, false) => None,
                (Container::Mp4 | Container::Mov, true) => Some("write_colr"),
                (Container::Mp4Fragmented, false) => Some("empty_moov+frag_keyframe"),
                (Container::Mp4Fragmented, true) => Some("empty_moov+frag_keyframe+write_colr"),
                (Container::Mkv | Container::Flv, _) => None,
            };

            let actual_movflags = policy.movflags(color);
            assert_eq!(
                actual_movflags.as_deref(),
                expected_movflags,
                "{container:?} / {color_label}: unexpected movflags"
            );
            // Zero behavioral change: plain MP4 never injects `faststart`.
            if let Some(ref flags) = actual_movflags {
                assert!(
                    !flags.contains("faststart"),
                    "{container:?} / {color_label}: unexpected faststart flag"
                );
            }

            let dict = policy.muxer_options(color);
            assert_eq!(dict.get("movflags"), expected_movflags);
        }

        for codec in [Codec::H264, Codec::HEVC, Codec::AV1] {
            for has_global_header in [false, true] {
                let expected_tag = if codec == Codec::HEVC && has_global_header && expected_isobmff
                {
                    Some(HVC1_CODEC_TAG)
                } else {
                    None
                };
                assert_eq!(
                    policy.codec_tag(codec.id(), has_global_header),
                    expected_tag,
                    "{container:?} / {codec:?} / global_header={has_global_header}"
                );
            }
        }
    }
}

#[test]
fn main10_catalog_is_native_first_and_uses_10bit_staging() {
    let expected = [
        ("hevc_nvenc", Pixel::P010LE, Pixel::P010LE),
        ("hevc_qsv", Pixel::P010LE, Pixel::P010LE),
        ("hevc_videotoolbox", Pixel::P010LE, Pixel::P010LE),
        ("hevc_amf", Pixel::P010LE, Pixel::P010LE),
        ("hevc_vaapi", Pixel::VAAPI, Pixel::P010LE),
        ("libx265", Pixel::YUV420P10LE, Pixel::YUV420P10LE),
    ];
    let budget = CodecBitrateBudget::for_codec(Codec::HEVC);
    let actual: Vec<_> = ALL_ENCODERS
        .iter()
        .filter_map(|spec| {
            let staging = spec.staging_for(BitDepth::Ten)?;
            assert_eq!(staging.uses_vaapi_upload(), spec.name == "hevc_vaapi");
            for quality in [Quality::default(), Quality::Value(80)] {
                let opts = super::super::options::build_encoder_opts(
                    spec.name,
                    quality,
                    None,
                    EncodeContext {
                        bit_depth: BitDepth::Ten,
                        ..EncodeContext::offline_1080p30()
                    },
                );
                let mut baseline =
                    opts_map(&build_encoder_opts(spec.name, quality, None, 1920, 1080));
                baseline.insert("profile".into(), "main10".into());

                // 10-bit HEVC applies the 1.20x bitrate headroom to bitrate-bearing options.
                let (base_b, base_max) = match quality {
                    Quality::Preset(preset) => budget.tier(preset),
                    Quality::Value(q) => (
                        interpolate_bitrate_mbps(
                            q,
                            budget.fast.0,
                            budget.balanced.0,
                            budget.high.0,
                        ),
                        interpolate_bitrate_mbps(
                            q,
                            budget.fast.1,
                            budget.balanced.1,
                            budget.high.1,
                        ),
                    ),
                };
                if baseline.contains_key("b") {
                    let b10 = scale_bitrate_mbps(base_b, 1920, 1080, 30.0, BitDepth::Ten);
                    baseline.insert("b".into(), format!("{b10}M"));
                }
                if baseline.contains_key("maxrate") {
                    let max10 = scale_bitrate_mbps(base_max, 1920, 1080, 30.0, BitDepth::Ten);
                    baseline.insert("maxrate".into(), format!("{max10}M"));
                    baseline.insert("bufsize".into(), format!("{}M", max10 * 2));
                }
                assert_eq!(opts_map(&opts), baseline, "{}", spec.name);
            }
            Some((
                spec.name,
                staging.encoder_pixel_format(),
                staging.staging_pixel_format(),
            ))
        })
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn main10_requires_hevc_and_rejects_unsupported_encoders_and_streaming() {
    use super::super::{EncodeError, VideoEncoder};
    use std::path::Path;

    let config = EncoderConfig {
        bit_depth: BitDepth::Ten,
        ..Default::default()
    };
    assert_eq!(config.auto_codec(), Codec::HEVC);
    assert_eq!(EncoderConfig::default().auto_codec(), Codec::H264);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.mp4");
    std::fs::write(&path, b"existing file").unwrap();
    let invalid = |path: &Path, config: &EncoderConfig, message: &str| {
        let result = VideoEncoder::new(path, 256, 128, (30, 1).into(), config);
        assert!(
            matches!(result, Err(EncodeError::InvalidConfig(reason)) if reason.contains(message)),
            "{config:?} should reject {message}"
        );
    };
    for codec in [Codec::H264, Codec::AV1] {
        invalid(
            &path,
            &EncoderConfig {
                codec: Some(codec),
                ..config.clone()
            },
            "requires HEVC Main 10",
        );
    }
    for name in [
        "libx264",
        "h264_nvenc",
        "hevc_mf",
        "hevc_v4l2m2m",
        "hevc_mediacodec",
        "custom_hevc",
    ] {
        invalid(
            &path,
            &EncoderConfig {
                encoder_name: Some(name.into()),
                ..config.clone()
            },
            name,
        );
    }
    invalid(
        &path,
        &EncoderConfig {
            container: Container::Flv,
            ..config.clone()
        },
        "FLV or RTMP",
    );
    let url = "rtmps://localhost/live";
    invalid(
        &path,
        &EncoderConfig {
            stream_url: Some(url.into()),
            ..config.clone()
        },
        "FLV or RTMP",
    );
    invalid(Path::new(url), &config, "FLV or RTMP");
    assert_eq!(std::fs::read(path).unwrap(), b"existing file");
}

#[test]
fn mediafoundation_numeric_quality_is_monotonic_and_scales_bitrate_with_resolution() {
    let parse_mbps = |value: &str| -> u32 {
        value
            .strip_suffix('M')
            .expect("bitrate should use 'M' suffix")
            .parse()
            .expect("bitrate should be integer Mbps")
    };

    for encoder in ["h264_mf", "hevc_mf"] {
        let mut prev_q = 0u32;
        let mut prev_1080p = 0u32;
        for q in 0..=100u8 {
            let opts_1080p = build_encoder_opts(encoder, Quality::Value(q), None, 1920, 1080);
            let opts_4k = build_encoder_opts(encoder, Quality::Value(q), None, 3840, 2160);

            assert_eq!(opts_1080p.get("rate_control"), Some("quality"));
            assert_eq!(opts_4k.get("rate_control"), Some("quality"));
            assert_eq!(opts_1080p.get("maxrate"), None);
            assert_eq!(opts_1080p.get("profile"), None);
            assert_eq!(opts_1080p.get("b:v"), None);

            let mf_q_1080p: u32 = opts_1080p.get("quality").unwrap().parse().unwrap();
            let mf_q_4k: u32 = opts_4k.get("quality").unwrap().parse().unwrap();
            assert_eq!(mf_q_1080p, mf_q_4k);
            assert!(
                (1..=100).contains(&mf_q_1080p),
                "{encoder} q={q}: quality {mf_q_1080p} out of valid MFT range 1..=100"
            );
            assert!(
                mf_q_1080p >= prev_q,
                "{encoder} q={q}: non-monotonic quality"
            );

            let b_1080p = parse_mbps(opts_1080p.get("b").unwrap());
            let b_4k = parse_mbps(opts_4k.get("b").unwrap());
            assert_eq!(
                b_4k,
                b_1080p * 4,
                "{encoder} q={q}: 4K bitrate should scale 4x"
            );
            assert!(
                b_1080p >= prev_1080p,
                "{encoder} q={q}: non-monotonic bitrate"
            );

            prev_q = mf_q_1080p;
            prev_1080p = b_1080p;
        }
    }

    // HEVC keeps lower fallback target bitrates than H.264 across presets and numeric quality.
    for quality in [
        Quality::Preset(QualityPreset::Fast),
        Quality::Preset(QualityPreset::Balanced),
        Quality::Preset(QualityPreset::High),
        Quality::Value(25),
        Quality::Value(50),
        Quality::Value(85),
    ] {
        let h264 = build_encoder_opts("h264_mf", quality, None, 3840, 2160);
        let hevc = build_encoder_opts("hevc_mf", quality, None, 3840, 2160);
        assert!(
            parse_mbps(hevc.get("b").unwrap()) < parse_mbps(h264.get("b").unwrap()),
            "{quality:?}: HEVC 4K bitrate should stay below H.264"
        );
    }
}
