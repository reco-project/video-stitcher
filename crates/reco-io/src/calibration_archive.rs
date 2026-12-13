//! Atomic calibration file persistence with flat archive history and UTC timestamps.
//!
//! Keeps archive filesystem I/O and RFC 3339 timestamp formatting in `reco-io`
//! while `reco-core` owns the pure [`Calibration`] schema, validation, and JSON
//! serialization. Shared by `reco-cli` and `reco-gui`.

use std::path::Path;

use reco_core::calibration::{
    ArchivedCalibration, Calibration, CalibrationError, CalibrationLoadError, CalibrationMetadata,
    MAX_ARCHIVE_ENTRIES,
};
use thiserror::Error;

/// Errors from saving a calibration file with metadata and archiving.
#[derive(Debug, Error)]
pub enum CalibrationSaveError {
    /// Calibration parameters failed validation before writing.
    #[error(transparent)]
    Invalid(#[from] CalibrationError),
    /// File I/O error while reading an existing file, writing the temp file, or renaming into place.
    #[error("cannot save calibration file '{path}': {source}")]
    Io {
        /// Target path that failed to save.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
}

/// Build [`CalibrationMetadata`] stamped with the current UTC time and this crate's package version.
pub fn metadata_now(
    lens_profile_id: Option<String>,
    source_footage: Vec<String>,
) -> CalibrationMetadata {
    CalibrationMetadata {
        saved_at: format_utc_rfc3339(std::time::SystemTime::now()),
        software_version: env!("CARGO_PKG_VERSION").to_owned(),
        lens_profile_id,
        source_footage,
    }
}

/// Validate and atomically save `calibration` with provenance `metadata`,
/// archiving any distinct prior calibration already stored at `path`.
///
/// # Archive invariants
///
/// - **First save (no existing file at `path`)**: writes `metadata` and omits
///   empty `archive` from JSON.
/// - **Re-save over a distinct existing calibration**: loads the existing
///   file, carries forward its `archive`, appends a flat
///   [`ArchivedCalibration`] of the prior calibration (stripping its inner
///   `archive` so entries never nest), and trims the oldest entries from the
///   front if the archive exceeds [`MAX_ARCHIVE_ENTRIES`].
/// - **Re-save over an identical existing calibration**
///   ([`Calibration::same_parameters`] is `true`): carries forward the existing
///   `archive` without pushing a duplicate entry and updates `metadata`.
/// - **Unreadable existing file** (corrupt JSON, unsupported schema, or
///   oversize): logs a warning and overwrites atomically without archiving;
///   filesystem I/O errors other than `NotFound` (such as a directory path or
///   missing permissions) return [`CalibrationSaveError::Io`].
/// - **Atomicity**: writes to a sibling temporary file in the target
///   directory, syncs it, and renames it into place so a failed write never
///   truncates the existing calibration file.
///
/// Returns the exact [`Calibration`] document written to disk (with updated
/// `metadata` and `archive`).
pub fn save_with_archive(
    calibration: &Calibration,
    path: &Path,
    metadata: CalibrationMetadata,
) -> Result<Calibration, CalibrationSaveError> {
    calibration.validate()?;

    let mut archive = match load_existing_for_archive(path)? {
        Some(existing) => {
            let mut history = existing.archive.clone();
            if !existing.same_parameters(calibration) {
                history.push(ArchivedCalibration::from_calibration(
                    &existing,
                    metadata.saved_at.clone(),
                ));
            }
            history
        }
        None => calibration.archive.clone(),
    };
    if archive.len() > MAX_ARCHIVE_ENTRIES {
        let overflow = archive.len() - MAX_ARCHIVE_ENTRIES;
        archive.drain(0..overflow);
    }

    let mut doc = calibration.clone();
    doc.metadata = Some(metadata);
    doc.archive = archive;

    let json = doc.to_json_pretty();
    write_file_atomic(path, json.as_bytes()).map_err(|source| CalibrationSaveError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(doc)
}

fn load_existing_for_archive(path: &Path) -> Result<Option<Calibration>, CalibrationSaveError> {
    match Calibration::from_file(path) {
        Ok(existing) => Ok(Some(existing)),
        Err(CalibrationLoadError::Io { source, .. })
            if source.kind() == std::io::ErrorKind::NotFound =>
        {
            Ok(None)
        }
        Err(CalibrationLoadError::Io { source, .. }) => Err(CalibrationSaveError::Io {
            path: path.display().to_string(),
            source,
        }),
        Err(err) => {
            log::warn!(
                "Existing calibration at {} could not be archived ({err}); overwriting without archiving prior contents",
                path.display()
            );
            Ok(None)
        }
    }
}

fn write_file_atomic(path: &Path, contents: &[u8]) -> Result<(), std::io::Error> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("calibration");
    let pid = std::process::id();

    let (temp_path, mut file) = loop {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{stem}.{pid}.{seq}.tmp"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => break (candidate, file),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    };

    if let Err(err) = file.write_all(contents).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(&temp_path);
        return Err(err);
    }
    drop(file);
    if let Err(err) = std::fs::rename(&temp_path, path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(err);
    }
    Ok(())
}

/// Format a [`std::time::SystemTime`] as an RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
///
/// Timestamps before the Unix epoch clamp to `1970-01-01T00:00:00Z`.
fn format_utc_rfc3339(time: std::time::SystemTime) -> String {
    let secs = time
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_unix_secs_utc(secs)
}

/// Convert Unix epoch seconds to an RFC 3339 UTC string using Howard Hinnant's
/// `civil_from_days` algorithm (exact for all proleptic Gregorian dates).
fn format_unix_secs_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    // Shift epoch from 1970-01-01 to 0000-03-01.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::{FieldRoi, Framing, Lens};
    use reco_core::projection::{CameraRig, SourcePoint};

    fn valid_cal() -> Calibration {
        Calibration::new(
            vec![Lens::flat(1920, 1080), Lens::flat(1920, 1080)],
            CameraRig::dual_yaw(0.5, 0.05),
            Framing {
                yaw: 0.0,
                tilt: 0.0,
                roll: 0.0,
            },
        )
    }

    #[test]
    fn utc_rfc3339_formatting_matches_known_dates() {
        assert_eq!(format_unix_secs_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_secs_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(format_unix_secs_utc(1_709_210_096), "2024-02-29T12:34:56Z");
        assert_eq!(format_unix_secs_utc(4_107_542_400), "2100-03-01T00:00:00Z");
        let pre_epoch = std::time::UNIX_EPOCH - std::time::Duration::from_secs(10);
        assert_eq!(format_utc_rfc3339(pre_epoch), "1970-01-01T00:00:00Z");
    }

    #[test]
    fn first_save_writes_metadata_and_omits_empty_archive() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("match.json");
        let cal = valid_cal();
        let meta = CalibrationMetadata {
            saved_at: "2026-05-01T10:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: Some("GoPro HERO10 - Wide - 3840x2160".into()),
            source_footage: vec!["left.mp4".into(), "right.mp4".into()],
        };

        let saved = save_with_archive(&cal, &path, meta.clone()).unwrap();
        assert_eq!(saved.metadata, Some(meta.clone()));
        assert!(saved.archive.is_empty());

        let raw = std::fs::read_to_string(&path).unwrap();
        let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let obj = value.as_object().unwrap();
        assert!(obj.contains_key("metadata"));
        assert!(!obj.contains_key("archive"));
        assert_eq!(value["metadata"]["saved_at"], "2026-05-01T10:00:00Z");
        assert_eq!(value["metadata"]["software_version"], "0.5.4");
        assert_eq!(
            value["metadata"]["lens_profile_id"],
            "GoPro HERO10 - Wide - 3840x2160"
        );
        assert_eq!(
            value["metadata"]["source_footage"],
            serde_json::json!(["left.mp4", "right.mp4"])
        );

        let loaded = Calibration::from_file(&path).unwrap();
        assert_eq!(loaded, saved);
        assert!(loaded.same_parameters(&cal));
    }

    #[test]
    fn consecutive_saves_archive_flatly_without_nesting() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("match.json");

        let mut v1 = valid_cal();
        v1.framing.roll = 0.01;
        let meta1 = CalibrationMetadata {
            saved_at: "2026-05-01T10:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: Some("profile-v1".into()),
            source_footage: vec!["l1.mp4".into(), "r1.mp4".into()],
        };
        save_with_archive(&v1, &path, meta1.clone()).unwrap();

        let mut v2 = valid_cal();
        v2.framing.roll = 0.02;
        v2.sync_offset = 3;
        let meta2 = CalibrationMetadata {
            saved_at: "2026-05-02T11:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: Some("profile-v2".into()),
            source_footage: vec!["l2.mp4".into(), "r2.mp4".into()],
        };
        save_with_archive(&v2, &path, meta2.clone()).unwrap();

        let mut v3 = valid_cal();
        v3.framing.roll = 0.03;
        v3.projection.camera_rig_mut().unwrap().blend_width_rad = 0.12;
        let meta3 = CalibrationMetadata {
            saved_at: "2026-05-03T12:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: None,
            source_footage: vec!["l3.mp4".into(), "r3.mp4".into()],
        };
        save_with_archive(&v3, &path, meta3.clone()).unwrap();

        let mut v4 = valid_cal();
        v4.framing.roll = 0.04;
        v4.lenses[0].correction = 0.75;
        let meta4 = CalibrationMetadata {
            saved_at: "2026-05-04T13:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: Some("profile-v4".into()),
            source_footage: vec!["l4.mp4".into(), "r4.mp4".into()],
        };
        let saved4 = save_with_archive(&v4, &path, meta4.clone()).unwrap();

        let raw = std::fs::read_to_string(&path).unwrap();
        let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let archive_json = value["archive"].as_array().unwrap();
        assert_eq!(archive_json.len(), 3);
        for entry in archive_json {
            assert!(
                !entry.as_object().unwrap().contains_key("archive"),
                "archived snapshot must never nest another archive: {entry}"
            );
        }

        let loaded = Calibration::from_file(&path).unwrap();
        assert_eq!(loaded, saved4);
        assert!(loaded.same_parameters(&v4));
        assert_eq!(loaded.metadata, Some(meta4));
        assert_eq!(loaded.archive.len(), 3);

        assert_eq!(loaded.archive[0].archived_at, "2026-05-02T11:00:00Z");
        assert_eq!(loaded.archive[0].metadata, Some(meta1));
        assert_eq!(loaded.archive[0].framing.roll, 0.01);

        assert_eq!(loaded.archive[1].archived_at, "2026-05-03T12:00:00Z");
        assert_eq!(loaded.archive[1].metadata, Some(meta2));
        assert_eq!(loaded.archive[1].framing.roll, 0.02);
        assert_eq!(loaded.archive[1].sync_offset, 3);

        assert_eq!(loaded.archive[2].archived_at, "2026-05-04T13:00:00Z");
        assert_eq!(loaded.archive[2].metadata, Some(meta3));
        assert_eq!(loaded.archive[2].framing.roll, 0.03);
        assert_eq!(
            loaded.archive[2]
                .projection
                .camera_rig()
                .unwrap()
                .blend_width_rad,
            0.12
        );

        let mut nested = value;
        nested["archive"][0]["archive"] = serde_json::json!([]);
        let err = serde_json::from_value::<Calibration>(nested).unwrap_err();
        assert!(err.to_string().contains("archive"), "{err}");
    }

    #[test]
    fn resave_over_legacy_file_archives_prior_parameters_without_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy_match.json");
        let legacy = valid_cal();
        legacy.to_file(&path).unwrap();

        let mut updated = legacy.clone();
        updated.framing.tilt = 0.08;
        let meta = CalibrationMetadata {
            saved_at: "2026-05-05T00:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: None,
            source_footage: Vec::new(),
        };

        save_with_archive(&updated, &path, meta.clone()).unwrap();
        let loaded = Calibration::from_file(&path).unwrap();
        assert_eq!(loaded.metadata, Some(meta));
        assert_eq!(loaded.archive.len(), 1);
        assert_eq!(loaded.archive[0].archived_at, "2026-05-05T00:00:00Z");
        assert_eq!(loaded.archive[0].metadata, None);
        assert_eq!(loaded.archive[0].lenses, legacy.lenses);
        assert_eq!(loaded.archive[0].projection, legacy.projection);
        assert_eq!(loaded.archive[0].framing, legacy.framing);
    }

    #[test]
    fn resave_with_identical_parameters_updates_metadata_without_duplicate_archive() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("match.json");

        let mut v1 = valid_cal();
        v1.framing.roll = 0.05;
        let meta1 = CalibrationMetadata {
            saved_at: "2026-05-01T00:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: None,
            source_footage: vec!["a.mp4".into()],
        };
        save_with_archive(&v1, &path, meta1).unwrap();

        let mut v2 = valid_cal();
        v2.framing.roll = 0.09;
        let meta2 = CalibrationMetadata {
            saved_at: "2026-05-02T00:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: None,
            source_footage: vec!["a.mp4".into()],
        };
        save_with_archive(&v2, &path, meta2).unwrap();

        let meta3 = CalibrationMetadata {
            saved_at: "2026-05-03T00:00:00Z".into(),
            software_version: "0.5.4".into(),
            lens_profile_id: Some("updated-profile".into()),
            source_footage: vec!["a.mp4".into(), "b.mp4".into()],
        };
        save_with_archive(&v2, &path, meta3.clone()).unwrap();

        let loaded = Calibration::from_file(&path).unwrap();
        assert_eq!(loaded.metadata, Some(meta3));
        assert_eq!(
            loaded.archive.len(),
            1,
            "identical re-save must not push a duplicate archive entry"
        );
        assert_eq!(loaded.archive[0].framing.roll, 0.05);
    }

    #[test]
    fn archive_is_capped_to_max_entries_keeping_most_recent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("capped.json");

        let total_saves = MAX_ARCHIVE_ENTRIES + 5;
        for step in 0..total_saves {
            let mut cal = valid_cal();
            cal.sync_offset = step as i64;
            let meta = CalibrationMetadata {
                saved_at: format!("2026-05-01T00:00:{:02}Z", step % 60),
                software_version: "0.5.4".into(),
                lens_profile_id: None,
                source_footage: Vec::new(),
            };
            save_with_archive(&cal, &path, meta).unwrap();
        }

        let loaded = Calibration::from_file(&path).unwrap();
        assert_eq!(loaded.sync_offset, (total_saves - 1) as i64);
        assert_eq!(loaded.archive.len(), MAX_ARCHIVE_ENTRIES);
        let first_expected = (total_saves - 1 - MAX_ARCHIVE_ENTRIES) as i64;
        assert_eq!(loaded.archive.first().unwrap().sync_offset, first_expected);
        assert_eq!(
            loaded.archive.last().unwrap().sync_offset,
            (total_saves - 2) as i64
        );
    }

    #[test]
    fn save_with_archive_preserves_all_fields_losslessly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("full.json");

        let mut v1 = valid_cal();
        v1.lenses[0].correction = 0.25;
        v1.projection.camera_rig_mut().unwrap().cameras[0].rotation = [0.0123, -0.5, -0.0045];
        v1.projection.camera_rig_mut().unwrap().cameras[1].rotation = [0.0067, 0.5, 0.0089];
        v1.projection.camera_rig_mut().unwrap().blend_width_rad = 0.11;
        v1.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = -0.1;
        v1.framing.tilt = 0.14;
        v1.framing.roll = -0.07;
        v1.sync_offset = -12;
        v1.sync_drift_ppm = -37.7;
        v1.field_roi = Some(FieldRoi {
            corners: [[1.0 / 11.0, 0.3], [0.7, 0.3], [0.7, 0.7], [1.0 / 11.0, 0.7]].map(
                |position| SourcePoint {
                    camera: 0,
                    position,
                },
            ),
        });

        let saved1 = save_with_archive(
            &v1,
            &path,
            metadata_now(Some("lens-a".into()), vec!["clip_l.mp4".into()]),
        )
        .unwrap();
        let loaded1 = Calibration::from_file(&path).unwrap();
        assert_eq!(loaded1, saved1);

        let mut v2 = v1.clone();
        v2.framing.tilt = 0.2;
        v2.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = 0.15;
        v2.sync_drift_ppm = 12.5;
        let saved2 = save_with_archive(
            &v2,
            &path,
            metadata_now(Some("lens-b".into()), vec!["clip_l2.mp4".into()]),
        )
        .unwrap();
        let loaded2 = Calibration::from_file(&path).unwrap();
        assert_eq!(loaded2, saved2);
        assert_eq!(loaded2.archive.len(), 1);
        assert_eq!(loaded2.archive[0].lenses, v1.lenses);
        assert_eq!(loaded2.archive[0].projection, v1.projection);
        assert_eq!(loaded2.archive[0].framing, v1.framing);
        assert_eq!(loaded2.archive[0].sync_offset, v1.sync_offset);
        assert_eq!(loaded2.archive[0].sync_drift_ppm, v1.sync_drift_ppm);
        assert_eq!(loaded2.archive[0].field_roi, v1.field_roi);
    }

    #[test]
    fn save_with_archive_rejects_invalid_calibration_without_modifying_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("match.json");

        let original =
            save_with_archive(&valid_cal(), &path, metadata_now(None, Vec::new())).unwrap();

        let mut invalid = valid_cal();
        invalid.lenses[0].fx = 0.0;
        let err = save_with_archive(&invalid, &path, metadata_now(None, Vec::new())).unwrap_err();
        assert!(matches!(err, CalibrationSaveError::Invalid(_)));
        assert_eq!(Calibration::from_file(&path).unwrap(), original);
    }

    #[test]
    fn save_with_archive_overwrites_unreadable_file_and_fails_on_directory() {
        let dir = tempfile::tempdir().unwrap();

        let corrupt = dir.path().join("corrupt.json");
        std::fs::write(&corrupt, "not valid json").unwrap();
        let cal = valid_cal();
        let saved = save_with_archive(&cal, &corrupt, metadata_now(None, Vec::new())).unwrap();
        assert!(saved.archive.is_empty());
        assert_eq!(Calibration::from_file(&corrupt).unwrap(), saved);

        let subdir = dir.path().join("as_dir.json");
        std::fs::create_dir(&subdir).unwrap();
        let err = save_with_archive(&cal, &subdir, metadata_now(None, Vec::new())).unwrap_err();
        assert!(matches!(err, CalibrationSaveError::Io { .. }));
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
    }
}
