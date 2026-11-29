//! Table-driven matrix tests over the declarative `ALL_ENCODERS` catalog,
//! `QualityModel`, `StagingMode`, and `ContainerPolicy`.

use std::collections::{BTreeMap, HashSet};

use super::super::catalog::{
    ALL_ENCODERS, EncoderFamily, StagingMode, find_encoder_spec, specs_for_codec,
    vaapi_peer_encoder, validate_selection,
};
use super::super::container::{ContainerPolicy, HVC1_CODEC_TAG, OutputColor};
use super::super::options::videotoolbox_quality_params;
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
    let numeric_qualities = [0u8, 50, 75, 100];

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
                    assert!(
                        opts.iter().next().is_none(),
                        "{}: DriverDefault spec must emit no preset options",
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
        ("vp9_nvenc", "cq", "26.00"),
        ("vp9_qsv", "global_quality", "26"),
        ("vp9_vaapi", "qp", "26"),
        ("vp9_amf", "qp_i", "26"),
        ("custom_videotoolbox", "global_quality", "60"),
        ("av1_mf", "quality", "65"),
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
        assert!(preset_opts.iter().next().is_none());

        let num_opts = build_encoder_opts(name, Quality::Value(50), None, 1920, 1080);
        assert_eq!(num_opts.get(key), Some(expected_q50), "{name}");
    }

    // Custom AMF sets both qp_i and qp_p.
    let amf = build_encoder_opts("vp9_amf", Quality::Value(50), None, 1920, 1080);
    assert_eq!(amf.get("qp_i"), Some("26"));
    assert_eq!(amf.get("qp_p"), Some("26"));

    // Custom MediaFoundation sets rate_control=quality alongside quality.
    let mf = build_encoder_opts("av1_mf", Quality::Value(50), None, 1920, 1080);
    assert_eq!(mf.get("rate_control"), Some("quality"));
    assert_eq!(mf.get("quality"), Some("65"));

    // Custom VideoToolbox uses HEVC curve when name starts with `hevc_`.
    let (vt_q, vt_maxrate) = videotoolbox_quality_params(75, true);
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
    // 1. h264_nvenc: preset + profile + spatial/temporal AQ + decimal cq override + 4K scaling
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
            ("profile", "high"),
            ("spatial-aq", "1"),
            ("temporal-aq", "1"),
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
            ("profile", "high"),
            ("spatial-aq", "1"),
            ("temporal-aq", "1"),
        ])
    );

    // 2. hevc_nvenc: main profile + lower ceilings + AQ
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
            ("profile", "main"),
            ("spatial-aq", "1"),
            ("temporal-aq", "1"),
        ])
    );

    // 3. av1_nvenc: MUST NOT set profile, spatial-aq, or temporal-aq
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
        ])
    );
    let av1_nvenc_num = build_encoder_opts("av1_nvenc", Quality::Value(50), None, 1920, 1080);
    assert_eq!(av1_nvenc_num.get("cq"), Some("26.00"));
    assert_eq!(av1_nvenc_num.get("profile"), None);
    assert_eq!(av1_nvenc_num.get("spatial-aq"), None);
    assert_eq!(av1_nvenc_num.get("temporal-aq"), None);

    // 4. h264_videotoolbox & hevc_videotoolbox
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_videotoolbox",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[
            ("global_quality", "70"),
            ("maxrate", "30M"),
            ("profile", "high"),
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
            ("global_quality", "70"),
            ("maxrate", "22M"),
            ("profile", "main"),
        ])
    );

    // 5. h264_qsv sets profile=high; hevc_qsv/av1_qsv omit profile; numeric is integer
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
            ("profile", "high"),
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
            ("global_quality", "26"),
            ("profile", "high"),
        ])
    );
    for qsv_no_profile in ["hevc_qsv", "av1_qsv"] {
        let opts = build_encoder_opts(
            qsv_no_profile,
            Quality::Preset(QualityPreset::Fast),
            None,
            1920,
            1080,
        );
        assert_eq!(
            opts_map(&opts),
            expected_map(&[("preset", "medium"), ("global_quality", "28")])
        );
    }

    // 6. h264_vaapi sets profile=high; hevc_vaapi/av1_vaapi omit profile; numeric is integer
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_vaapi",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[("qp", "19"), ("profile", "high")])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_vaapi",
            Quality::Value(50),
            None,
            1920,
            1080
        )),
        expected_map(&[("qp", "26"), ("profile", "high")])
    );
    for vaapi_no_profile in ["hevc_vaapi", "av1_vaapi"] {
        let opts = build_encoder_opts(
            vaapi_no_profile,
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080,
        );
        assert_eq!(opts_map(&opts), expected_map(&[("qp", "23")]));
    }

    // 7. h264_amf: cqp + balanced quality + integer qp_i/qp_p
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
            ("qp_i", "18"),
            ("qp_p", "18"),
            ("rc", "cqp"),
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
            ("qp_i", "26"),
            ("qp_p", "26"),
            ("rc", "cqp"),
        ])
    );

    // 8. h264_v4l2m2m: driver defaults (empty dict)
    assert!(
        opts_map(&build_encoder_opts(
            "h264_v4l2m2m",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        ))
        .is_empty()
    );

    // 9. libx264: retuned CRF/preset ladder + decimal crf formatting + profile=high
    // (ignoring optional Tegra `threads`)
    for (quality, expected_preset, expected_crf) in [
        (Quality::Preset(QualityPreset::Fast), "veryfast", "26"),
        (Quality::Preset(QualityPreset::Balanced), "veryfast", "23"),
        (Quality::Preset(QualityPreset::High), "fast", "19"),
        (Quality::Value(25), "veryfast", "33.00"),
        (Quality::Value(50), "veryfast", "26.00"),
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
            ]),
            "libx264 {quality:?}"
        );
    }

    // 9b. h264_mf & hevc_mf: rate_control=quality + AVEncCommonQuality + resolution-scaled b
    // (must not emit maxrate, profile, or b:v).
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Preset(QualityPreset::Fast),
            None,
            1920,
            1080
        )),
        expected_map(&[("rate_control", "quality"), ("quality", "60"), ("b", "8M"),])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Preset(QualityPreset::Balanced),
            None,
            1920,
            1080
        )),
        expected_map(&[("rate_control", "quality"), ("quality", "75"), ("b", "12M"),])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Preset(QualityPreset::High),
            None,
            3840,
            2160
        )),
        expected_map(&[("rate_control", "quality"), ("quality", "85"), ("b", "80M"),])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_mf",
            Quality::Preset(QualityPreset::Fast),
            None,
            1920,
            1080
        )),
        expected_map(&[("rate_control", "quality"), ("quality", "60"), ("b", "6M"),])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_mf",
            Quality::Preset(QualityPreset::Balanced),
            None,
            3840,
            2160
        )),
        expected_map(&[("rate_control", "quality"), ("quality", "75"), ("b", "36M"),])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_mf",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[("rate_control", "quality"), ("quality", "85"), ("b", "15M"),])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Value(0),
            None,
            1920,
            1080
        )),
        expected_map(&[("rate_control", "quality"), ("quality", "35"), ("b", "8M"),])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "h264_mf",
            Quality::Value(50),
            None,
            1920,
            1080
        )),
        expected_map(&[("rate_control", "quality"), ("quality", "65"), ("b", "12M"),])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "hevc_mf",
            Quality::Value(100),
            None,
            3840,
            2160
        )),
        expected_map(&[("rate_control", "quality"), ("quality", "95"), ("b", "60M"),])
    );

    // 10. libx265: decimal crf formatting + profile=main
    assert_eq!(
        opts_map(&build_encoder_opts(
            "libx265",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[("preset", "medium"), ("crf", "21"), ("profile", "main")])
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
            ("crf", "33.00"),
            ("profile", "main"),
        ])
    );

    // 11. libsvtav1: integer crf formatting, no profile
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
        expected_map(&[("preset", "7"), ("crf", "26")])
    );

    // 12. libaom-av1: crf + cpu-used + row-mt=1, integer crf formatting, no preset
    assert_eq!(
        opts_map(&build_encoder_opts(
            "libaom-av1",
            Quality::Preset(QualityPreset::High),
            None,
            1920,
            1080
        )),
        expected_map(&[("crf", "25"), ("cpu-used", "4"), ("row-mt", "1")])
    );
    assert_eq!(
        opts_map(&build_encoder_opts(
            "libaom-av1",
            Quality::Value(50),
            None,
            1920,
            1080
        )),
        expected_map(&[("crf", "26"), ("cpu-used", "6"), ("row-mt", "1")])
    );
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
                    1920,
                    1080,
                    BitDepth::Ten,
                );
                let mut baseline =
                    opts_map(&build_encoder_opts(spec.name, quality, None, 1920, 1080));
                baseline.insert("profile".into(), "main10".into());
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
