//! Code-generated encoder & container catalog snapshot for documentation.
//!
//! Serializes [`ALL_ENCODERS`] and [`ContainerPolicy`] directly to
//! `docs/generated/encoders.json`. Fails in CI if the committed snapshot drifts
//! from Rust source; regenerate with:
//! `RECO_UPDATE_DOCS=1 cargo test -p reco-io exported_encoder_catalog_matches_docs_json`

use std::path::PathBuf;

use serde::Serialize;

use super::super::catalog::{ALL_ENCODERS, EncoderSpec, QualityModel};
use super::super::container::{ALL_CONTAINERS, ContainerPolicy};
use crate::output::BitDepth;

#[derive(Serialize)]
struct EncodersDoc {
    schema_version: u32,
    encoders: Vec<EncoderEntry>,
    containers: Vec<ContainerEntry>,
}

#[derive(Serialize)]
struct EncoderEntry {
    name: &'static str,
    codec: &'static str,
    family: &'static str,
    hardware: bool,
    staging_8bit: &'static str,
    main10: bool,
    staging_10bit: Option<&'static str>,
    numeric_quality: bool,
    max_width: u32,
    max_height: u32,
    presets_1080p: String,
}

#[derive(Serialize)]
struct ContainerEntry {
    name: &'static str,
    muxer: &'static str,
    codecs: &'static str,
    hdr10: bool,
    fragmented: bool,
    hevc_tag: Option<&'static str>,
}

fn format_presets(model: QualityModel) -> String {
    match model {
        QualityModel::NvencVbr {
            fast,
            balanced,
            high,
            ..
        } => format!(
            "Fast: {}/{}M CQ{} · Bal: {}/{}M CQ{} · High: {}/{}M CQ{}",
            fast.bitrate_mbps,
            fast.maxrate_mbps,
            fast.cq,
            balanced.bitrate_mbps,
            balanced.maxrate_mbps,
            balanced.cq,
            high.bitrate_mbps,
            high.maxrate_mbps,
            high.cq,
        ),
        QualityModel::Qsv { .. } => "QSV global quality".into(),
        QualityModel::VideoToolbox {
            fast_maxrate_mbps,
            balanced_maxrate_mbps,
            high_maxrate_mbps,
            ..
        } => format!(
            "Maxrate {fast_maxrate_mbps} / {balanced_maxrate_mbps} / {high_maxrate_mbps} Mbps"
        ),
        QualityModel::VaapiQp { .. } => "VAAPI constant QP".into(),
        QualityModel::AmfCqp => "AMF constant QP".into(),
        QualityModel::MediaFoundation {
            fast,
            balanced,
            high,
        } => format!(
            "Fast: Q{} {}M · Bal: Q{} {}M · High: Q{} {}M",
            fast.quality,
            fast.bitrate_mbps,
            balanced.quality,
            balanced.bitrate_mbps,
            high.quality,
            high.bitrate_mbps,
        ),
        QualityModel::SoftwareCrf {
            fast,
            balanced,
            high,
            ..
        } => format!(
            "Fast: CRF {} ({}) · Bal: CRF {} ({}) · High: CRF {} ({})",
            fast.crf, fast.preset, balanced.crf, balanced.preset, high.crf, high.preset,
        ),
        QualityModel::SoftwareAomCrf {
            fast,
            balanced,
            high,
        } => format!(
            "Fast: CRF {} (cpu {}) · Bal: CRF {} (cpu {}) · High: CRF {} (cpu {})",
            fast.crf, fast.cpu_used, balanced.crf, balanced.cpu_used, high.crf, high.cpu_used,
        ),
        QualityModel::DriverDefault => "Driver default".into(),
    }
}

fn entry_from_spec(spec: &EncoderSpec) -> EncoderEntry {
    let staging_10bit = spec.staging_for(BitDepth::Ten).map(|mode| mode.label());
    EncoderEntry {
        name: spec.name,
        codec: spec.codec.label(),
        family: spec.family.label(),
        hardware: spec.is_hardware(),
        staging_8bit: spec.staging.label(),
        main10: staging_10bit.is_some(),
        staging_10bit,
        numeric_quality: spec.quality_model.supports_numeric_quality(),
        max_width: spec.max_width,
        max_height: spec.max_height,
        presets_1080p: format_presets(spec.quality_model),
    }
}

fn container_entries() -> Vec<ContainerEntry> {
    ALL_CONTAINERS
        .iter()
        .map(|spec| {
            let policy = ContainerPolicy::for_container(spec.container);
            let hevc_tag = policy
                .codec_tag(ffmpeg_next::codec::Id::HEVC, true)
                .map(|_| "hvc1");
            ContainerEntry {
                name: spec.name,
                muxer: policy.muxer_name(),
                codecs: spec.codecs,
                hdr10: spec.hdr10,
                fragmented: policy.is_fragmented(),
                hevc_tag,
            }
        })
        .collect()
}

fn docs_json_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("docs/generated/encoders.json")
}

#[test]
fn exported_encoder_catalog_matches_docs_json() {
    let doc = EncodersDoc {
        schema_version: 1,
        encoders: ALL_ENCODERS.iter().map(entry_from_spec).collect(),
        containers: container_entries(),
    };
    let mut actual = serde_json::to_string_pretty(&doc).expect("serialize encoder catalog");
    actual.push('\n');

    let path = docs_json_path();
    if std::env::var_os("RECO_UPDATE_DOCS").is_some() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create docs/generated");
        }
        std::fs::write(&path, &actual).expect("write docs/generated/encoders.json");
        return;
    }

    let expected = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "missing {} ({err}); run `RECO_UPDATE_DOCS=1 cargo test -p reco-io exported_encoder_catalog_matches_docs_json`",
            path.display()
        )
    });
    assert_eq!(
        actual,
        expected,
        "{} is out of date; run `RECO_UPDATE_DOCS=1 cargo test -p reco-io exported_encoder_catalog_matches_docs_json`",
        path.display()
    );
}
