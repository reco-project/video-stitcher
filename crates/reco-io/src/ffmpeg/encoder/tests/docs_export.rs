//! Code-generated encoder & container catalog snapshot for documentation.
//!
//! Serializes [`ALL_ENCODERS`] and [`ContainerPolicy`] to `docs/generated/encoders.json`.
//! Regenerate with:
//! `RECO_UPDATE_DOCS=1 cargo test -p reco-io --lib exported_encoder_catalog_matches_docs_json`

use std::path::PathBuf;

use serde::Serialize;

use super::super::catalog::{
    ALL_BITRATE_BUDGETS, ALL_ENCODERS, CodecBitrateBudget, EncoderSpec, QualityModel,
};
use super::super::container::{ALL_CONTAINERS, ContainerPolicy};
use crate::output::BitDepth;

#[derive(Serialize)]
struct EncodersDoc {
    schema_version: u32,
    bitrate_budgets: Vec<BitrateBudgetEntry>,
    encoders: Vec<EncoderEntry>,
    containers: Vec<ContainerEntry>,
}

#[derive(Serialize)]
struct BitrateBudgetEntry {
    codec: &'static str,
    fast_target_mbps: u32,
    fast_maxrate_mbps: u32,
    balanced_target_mbps: u32,
    balanced_maxrate_mbps: u32,
    high_target_mbps: u32,
    high_maxrate_mbps: u32,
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
    b_frame_policy: String,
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

fn format_presets(spec: &EncoderSpec) -> String {
    let [f, b, h] = CodecBitrateBudget::for_codec(spec.codec).tiers;
    match spec.quality_model {
        QualityModel::NvencVbr { cq, presets, .. } => format!(
            "Fast: {}/{}M CQ{} ({}) · Bal: {}/{}M CQ{} ({}) · High: {}/{}M CQ{} ({})",
            f.0, f.1, cq[0], presets[0], b.0, b.1, cq[1], presets[1], h.0, h.1, cq[2], presets[2],
        ),
        QualityModel::Qsv { gq: q, .. } | QualityModel::VideoToolbox { quality: q, .. } => format!(
            "Fast: Q{} (max {}M) · Bal: Q{} (max {}M) · High: Q{} (max {}M)",
            q[0], f.1, q[1], b.1, q[2], h.1,
        ),
        QualityModel::VaapiQp {
            qp,
            use_global_quality: true,
            ..
        } => format!("CQP q_index {} / {} / {}", qp[0], qp[1], qp[2]),
        QualityModel::VaapiQp { qp, .. } => format!("QP {} / {} / {}", qp[0], qp[1], qp[2]),
        QualityModel::AmfCqp { qp } => format!("CQP {} / {} / {}", qp[0], qp[1], qp[2]),
        QualityModel::MediaFoundation { quality: q } => format!(
            "Fast: Q{} {}M · Bal: Q{} {}M · High: Q{} {}M",
            q[0], f.0, q[1], b.0, q[2], h.0,
        ),
        QualityModel::SoftwareCrf { crf, presets, .. } => format!(
            "Fast: CRF {} ({}) · Bal: CRF {} ({}) · High: CRF {} ({})",
            crf[0], presets[0], crf[1], presets[1], crf[2], presets[2],
        ),
        QualityModel::SoftwareAomCrf { crf, cpu_used } => format!(
            "Fast: CRF {} (cpu {}) · Bal: CRF {} (cpu {}) · High: CRF {} (cpu {})",
            crf[0], cpu_used[0], crf[1], cpu_used[1], crf[2], cpu_used[2],
        ),
        QualityModel::DriverDefault => "Driver default".into(),
    }
}

#[test]
fn exported_encoder_catalog_matches_docs_json() {
    let doc = EncodersDoc {
        schema_version: 1,
        bitrate_budgets: ALL_BITRATE_BUDGETS
            .iter()
            .map(|b| BitrateBudgetEntry {
                codec: b.codec.label(),
                fast_target_mbps: b.tiers[0].0,
                fast_maxrate_mbps: b.tiers[0].1,
                balanced_target_mbps: b.tiers[1].0,
                balanced_maxrate_mbps: b.tiers[1].1,
                high_target_mbps: b.tiers[2].0,
                high_maxrate_mbps: b.tiers[2].1,
            })
            .collect(),
        encoders: ALL_ENCODERS
            .iter()
            .map(|spec| {
                let staging_10bit = spec.staging_for(BitDepth::Ten).map(|m| m.label());
                EncoderEntry {
                    name: spec.name,
                    codec: spec.codec.label(),
                    family: spec.family.label(),
                    hardware: spec.is_hardware(),
                    staging_8bit: spec.staging.label(),
                    main10: staging_10bit.is_some(),
                    staging_10bit,
                    numeric_quality: spec.quality_model.supports_numeric_quality(),
                    b_frame_policy: spec.b_frames.label(),
                    max_width: spec.max_width,
                    max_height: spec.max_height,
                    presets_1080p: format_presets(spec),
                }
            })
            .collect(),
        containers: ALL_CONTAINERS
            .iter()
            .map(|spec| {
                let policy = ContainerPolicy::for_container(spec.container);
                ContainerEntry {
                    name: spec.name,
                    muxer: policy.muxer_name(),
                    codecs: spec.codecs,
                    hdr10: spec.hdr10,
                    fragmented: policy.is_fragmented(),
                    hevc_tag: policy
                        .codec_tag(ffmpeg_next::codec::Id::HEVC, true)
                        .map(|_| "hvc1"),
                }
            })
            .collect(),
    };
    let mut actual = serde_json::to_string_pretty(&doc).expect("serialize encoder catalog");
    actual.push('\n');

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/generated/encoders.json");
    if std::env::var_os("RECO_UPDATE_DOCS").is_some() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create docs/generated");
        }
        std::fs::write(&path, &actual).expect("write docs/generated/encoders.json");
        return;
    }

    let expected = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!("missing {} ({err})", path.display());
    });
    assert_eq!(actual, expected, "{} is out of date", path.display());
}
