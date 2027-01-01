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
            let backup = preserve_unparseable_backup(path)?;
            log::warn!(
                "Existing calibration at {} could not be archived ({err}); preserved backup at {} before overwriting",
                path.display(),
                backup.display()
            );
            Ok(None)
        }
    }
}

/// Copy an existing unparseable or incompatible calibration file to a non-clobbering
/// sibling `.bak` path before overwriting it so prior history is never silently lost.
fn preserve_unparseable_backup(path: &Path) -> Result<std::path::PathBuf, CalibrationSaveError> {
    let raw = std::fs::read(path).map_err(|source| CalibrationSaveError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("calibration");
    let mut seq = 0u32;
    loop {
        let name = if seq == 0 {
            format!("{stem}.bak")
        } else {
            format!("{stem}.bak.{seq}")
        };
        let candidate = parent.join(name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut file) => {
                use std::io::Write;
                if let Err(source) = file.write_all(&raw).and_then(|()| file.sync_all()) {
                    let _ = std::fs::remove_file(&candidate);
                    return Err(CalibrationSaveError::Io {
                        path: candidate.display().to_string(),
                        source,
                    });
                }
                return Ok(candidate);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                seq = seq.saturating_add(1);
                continue;
            }
            Err(source) => {
                return Err(CalibrationSaveError::Io {
                    path: candidate.display().to_string(),
                    source,
                });
            }
        }
    }
}

pub(crate) fn write_file_atomic(path: &Path, contents: &[u8]) -> Result<(), std::io::Error> {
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
    use reco_core::calibration::{FieldCorners, Framing, Lens};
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
    fn utc_formatting_first_save_flat_archive_dedup_cap_and_error_contracts() {
        // UTC RFC 3339 formatting across leap years, century, and pre-epoch clamp.
        for (secs, exp) in [
            (0, "1970-01-01T00:00:00Z"),
            (951_782_400, "2000-02-29T00:00:00Z"),
            (1_709_210_096, "2024-02-29T12:34:56Z"),
            (4_107_542_400, "2100-03-01T00:00:00Z"),
        ] {
            assert_eq!(format_unix_secs_utc(secs), exp);
        }
        assert_eq!(
            format_utc_rfc3339(std::time::UNIX_EPOCH - std::time::Duration::from_secs(10)),
            "1970-01-01T00:00:00Z"
        );

        let dir = tempfile::tempdir().unwrap();
        let meta = |t: &str, id: Option<&str>, src: &[&str]| CalibrationMetadata {
            saved_at: t.into(),
            software_version: "0.5.4".into(),
            lens_profile_id: id.map(Into::into),
            source_footage: src.iter().map(|s| (*s).into()).collect(),
        };

        // 1. First save writes metadata and omits empty archive; consecutive saves archive flatly;
        //    identical resave updates metadata without duplicating archive.
        let path = dir.path().join("match.json");
        let mut v1 = valid_cal();
        v1.lenses[0].correction = 0.25;
        v1.projection.camera_rig_mut().unwrap().cameras[0].rotation = [0.0123, -0.5, -0.0045];
        v1.projection.camera_rig_mut().unwrap().blend_width_rad = 0.11;
        v1.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = -0.1;
        v1.framing.roll = 0.01;
        v1.sync_offset_us = -400_000;
        v1.sync_drift_ppm = -37.7;
        v1.field_corners = Some(FieldCorners::new(
            [[1.0 / 11.0, 0.3], [0.7, 0.3], [0.7, 0.7], [1.0 / 11.0, 0.7]].map(|position| {
                reco_core::projection::RigPoint::Source(SourcePoint {
                    camera: 0,
                    position,
                })
            }),
        ));
        let m1 = meta(
            "2026-05-01T10:00:00Z",
            Some("lens-a"),
            &["l1.mp4", "r1.mp4"],
        );
        let saved1 = save_with_archive(&v1, &path, m1.clone()).unwrap();
        assert!(saved1.archive.is_empty());
        let raw_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(raw_val.as_object().unwrap().contains_key("metadata"));
        assert!(!raw_val.as_object().unwrap().contains_key("archive"));
        assert_eq!(Calibration::from_file(&path).unwrap(), saved1);

        let mut v2 = v1.clone();
        v2.framing.roll = 0.02;
        v2.sync_offset_us = 100_000;
        v2.sync_drift_ppm = 12.5;
        let m2 = meta("2026-05-02T11:00:00Z", Some("lens-b"), &["l2.mp4"]);
        save_with_archive(&v2, &path, m2.clone()).unwrap();

        let m2_dup = meta("2026-05-02T12:00:00Z", Some("lens-b2"), &["l2.mp4"]);
        save_with_archive(&v2, &path, m2_dup.clone()).unwrap();
        let after_dup = Calibration::from_file(&path).unwrap();
        assert_eq!(
            (after_dup.metadata, after_dup.archive.len()),
            (Some(m2_dup.clone()), 1)
        );

        let mut v3 = v2.clone();
        v3.framing.roll = 0.03;
        let m3 = meta("2026-05-03T12:00:00Z", None, &["l3.mp4"]);
        save_with_archive(&v3, &path, m3.clone()).unwrap();
        let loaded = Calibration::from_file(&path).unwrap();
        assert_eq!(loaded.archive.len(), 2);
        assert_eq!(
            (&loaded.archive[0].archived_at, &loaded.archive[0].metadata),
            (&m2.saved_at, &Some(m1))
        );
        assert_eq!(
            (&loaded.archive[0].lenses, &loaded.archive[0].field_corners),
            (&v1.lenses, &v1.field_corners)
        );
        assert_eq!(
            (&loaded.archive[1].archived_at, &loaded.archive[1].metadata),
            (&m3.saved_at, &Some(m2_dup))
        );
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(
            json["archive"]
                .as_array()
                .unwrap()
                .iter()
                .all(|e| !e.as_object().unwrap().contains_key("archive"))
        );
        json["archive"][0]["archive"] = serde_json::json!([]);
        assert!(serde_json::from_value::<Calibration>(json).is_err());

        // 2. Resave over legacy file archives prior params with metadata = None.
        let legacy_path = dir.path().join("legacy.json");
        let legacy = valid_cal();
        legacy.to_file(&legacy_path).unwrap();
        let mut updated = legacy.clone();
        updated.framing.tilt = 0.08;
        save_with_archive(
            &updated,
            &legacy_path,
            meta("2026-05-05T00:00:00Z", None, &[]),
        )
        .unwrap();
        let l = Calibration::from_file(&legacy_path).unwrap();
        assert_eq!(
            (
                l.archive.len(),
                &l.archive[0].metadata,
                &l.archive[0].framing
            ),
            (1, &None, &legacy.framing)
        );

        // 3. Archive cap retains most recent MAX_ARCHIVE_ENTRIES.
        let capped = dir.path().join("capped.json");
        let total = MAX_ARCHIVE_ENTRIES + 5;
        for step in 0..total {
            let mut c = valid_cal();
            c.sync_offset_us = step as i64 * 1_000;
            save_with_archive(
                &c,
                &capped,
                meta(&format!("2026-05-01T00:00:{:02}Z", step % 60), None, &[]),
            )
            .unwrap();
        }
        let c_loaded = Calibration::from_file(&capped).unwrap();
        assert_eq!(c_loaded.archive.len(), MAX_ARCHIVE_ENTRIES);
        assert_eq!(
            c_loaded.archive.first().unwrap().sync_offset_us,
            (total - 1 - MAX_ARCHIVE_ENTRIES) as i64 * 1_000
        );
        assert_eq!(
            c_loaded.archive.last().unwrap().sync_offset_us,
            (total - 2) as i64 * 1_000
        );

        // 4. Invalid calibration leaves existing file intact; corrupt JSON overwritten; directory fails cleanly.
        let mut invalid = valid_cal();
        invalid.lenses[0].fx = 0.0;
        assert!(matches!(
            save_with_archive(&invalid, &path, metadata_now(None, vec![])),
            Err(CalibrationSaveError::Invalid(_))
        ));
        assert_eq!(Calibration::from_file(&path).unwrap(), loaded);

        let corrupt = dir.path().join("corrupt.json");
        std::fs::write(&corrupt, "not json").unwrap();
        let recovered =
            save_with_archive(&valid_cal(), &corrupt, metadata_now(None, vec![])).unwrap();
        assert_eq!(Calibration::from_file(&corrupt).unwrap(), recovered);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("corrupt.json.bak")).unwrap(),
            "not json"
        );

        let incompat = dir.path().join("legacy_field_roi.json");
        let legacy_json =
            r#"{"schema_version":4,"field_roi":null,"archive":[{"sync_offset_us":5000}]}"#;
        std::fs::write(&incompat, legacy_json).unwrap();
        let replaced =
            save_with_archive(&valid_cal(), &incompat, metadata_now(None, vec![])).unwrap();
        assert_eq!(Calibration::from_file(&incompat).unwrap(), replaced);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("legacy_field_roi.json.bak")).unwrap(),
            legacy_json
        );

        let subdir = dir.path().join("as_dir.json");
        std::fs::create_dir(&subdir).unwrap();
        assert!(matches!(
            save_with_archive(&valid_cal(), &subdir, metadata_now(None, vec![])),
            Err(CalibrationSaveError::Io { .. })
        ));
        assert!(
            std::fs::read_dir(dir.path())
                .unwrap()
                .filter_map(Result::ok)
                .all(|e| !e.file_name().to_string_lossy().ends_with(".tmp"))
        );
    }
}
