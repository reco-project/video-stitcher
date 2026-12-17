//! Canonical, serializable calibration document (source of truth for runtime geometry).

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::projection;

/// Maximum allowed dimension (width or height) in pixels.
pub const MAX_DIM: u32 = 8192;
const SCHEMA_VERSION: u32 = 3;
const MAX_SYNC_OFFSET_FRAMES: i64 = 100_000;
/// Maximum realistic inter-camera clock drift in parts per million (±1%).
pub const MAX_SYNC_DRIFT_PPM: f64 = 10_000.0;
const VALIDATION_EPSILON: f64 = 1e-6;
/// Maximum prior calibration snapshots retained in [`Calibration::archive`].
pub const MAX_ARCHIVE_ENTRIES: usize = 32;
const MAX_CALIBRATION_FILE_SIZE: u64 = 1_048_576;

fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}
fn default_correction() -> f32 {
    1.0
}

/// Errors produced by [`Calibration::validate`].
#[derive(Debug, Clone, Error)]
pub enum CalibrationError {
    /// Field observations do not define a finite convex region under this calibration.
    #[error("invalid field region: {0}")]
    InvalidFieldRegion(String),
    /// The document declares an unsupported schema version.
    #[error(
        "unsupported calibration schema version {found}; this reco requires version {SCHEMA_VERSION}"
    )]
    UnsupportedSchemaVersion {
        /// Declared document version.
        found: u32,
    },
    /// A value is outside its allowed range.
    #[error("{field} must be in [{min}, {max}], got {value}")]
    OutOfRange {
        /// Dotted field path.
        field: String,
        /// Offending value.
        value: f64,
        /// Inclusive lower bound.
        min: f64,
        /// Inclusive upper bound.
        max: f64,
    },
    /// A required dimension (width or height) is zero.
    #[error("lens[{index}] {field} must be > 0, got {value}")]
    ZeroDimension {
        /// Index of the offending lens.
        index: usize,
        /// Field name (`"width"` or `"height"`).
        field: &'static str,
        /// Offending value.
        value: u32,
    },
    /// A dimension exceeds [`MAX_DIM`].
    #[error("lens[{index}] {field} exceeds the maximum of {max}, got {value}")]
    DimensionTooLarge {
        /// Index of the offending lens.
        index: usize,
        /// Field name.
        field: &'static str,
        /// Offending value.
        value: u32,
        /// Maximum limit.
        max: u32,
    },
    /// A float field is NaN or infinite.
    #[error("field '{field}' must be finite, got {value}")]
    NonFiniteFloat {
        /// Dotted field path.
        field: String,
        /// Offending value as string.
        value: String,
    },
    /// A value is too small for downstream division or normalization.
    #[error("field '{field}' must be > {epsilon}, got {value}")]
    ValueTooSmall {
        /// Dotted field path.
        field: String,
        /// Offending value.
        value: f64,
        /// Minimum threshold.
        epsilon: f64,
    },
    /// The calibration has no lenses.
    #[error("calibration must have at least one lens")]
    NoLenses,
    /// Lens count does not match what the projection consumes.
    #[error("{projection} calibration needs exactly {expected} lens(es), got {found}")]
    LensCountMismatch {
        /// Projection name.
        projection: &'static str,
        /// Expected lens count.
        expected: usize,
        /// Actual lens count.
        found: usize,
    },
    /// `sync_offset` is outside the allowed frame range.
    #[error("sync_offset must be in [{min}, {max}] frames, got {value}")]
    SyncOffsetOutOfRange {
        /// Offending value.
        value: i64,
        /// Minimum allowed.
        min: i64,
        /// Maximum allowed.
        max: i64,
    },
}

/// Validated stereo frame-pairing schedule from initial `offset` and clock `drift_ppm`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSync {
    offset: i64,
    drift_ppm: f64,
}

impl Eq for FrameSync {}
impl Default for FrameSync {
    fn default() -> Self {
        Self::ZERO
    }
}

impl FrameSync {
    /// Zero offset and zero clock drift (1:1 pairing from frame 0).
    pub const ZERO: Self = Self {
        offset: 0,
        drift_ppm: 0.0,
    };

    /// Construct a constant-offset schedule with zero clock drift.
    pub const fn with_offset(offset: i64) -> Self {
        Self {
            offset,
            drift_ppm: 0.0,
        }
    }

    /// Construct a validated stereo sync schedule with initial `offset` and `drift_ppm`.
    pub fn new(offset: i64, drift_ppm: f64) -> Result<Self, CalibrationError> {
        expect_finite("sync_drift_ppm", drift_ppm)?;
        expect_in_range(
            "sync_drift_ppm",
            drift_ppm,
            -MAX_SYNC_DRIFT_PPM,
            MAX_SYNC_DRIFT_PPM,
        )?;
        Ok(Self {
            offset,
            drift_ppm: if drift_ppm == 0.0 { 0.0 } else { drift_ppm },
        })
    }

    /// Initial stereo frame offset at aligned frame 0 (positive skips right leading frames).
    pub const fn offset(&self) -> i64 {
        self.offset
    }
    /// Relative clock drift in parts per million (camera 1 relative to camera 0).
    pub const fn drift_ppm(&self) -> f64 {
        self.drift_ppm
    }
    /// Leading frames discarded from camera 0 (left) before aligned frame 0.
    pub const fn left_start(&self) -> u64 {
        if self.offset < 0 {
            self.offset.unsigned_abs()
        } else {
            0
        }
    }
    /// Leading frames discarded from camera 1 (right) before aligned frame 0.
    pub const fn right_start(&self) -> u64 {
        if self.offset > 0 {
            self.offset.unsigned_abs()
        } else {
            0
        }
    }

    /// Cumulative integer frame slip applied to camera 1 at `aligned_frame` (exact `u128` arithmetic).
    pub fn slip_at(&self, aligned_frame: u64) -> i64 {
        const SLIP_DENOM: u128 = 1_000_000_000_000_000;
        if self.drift_ppm == 0.0 || aligned_frame == 0 {
            return 0;
        }
        let rate_scaled = (self.drift_ppm.abs() * 1_000_000_000.0).round() as u128;
        let mag = ((u128::from(aligned_frame) * rate_scaled + SLIP_DENOM / 2) / SLIP_DENOM) as i64;
        if self.drift_ppm.is_sign_negative() {
            -mag
        } else {
            mag
        }
    }

    /// Zero-based raw frame index in `camera` paired with `aligned_frame` (`None` on `u64` overflow).
    pub fn camera_frame(
        &self,
        camera_count: usize,
        camera: usize,
        aligned_frame: u64,
    ) -> Option<u64> {
        if camera_count != 2 {
            return Some(aligned_frame);
        }
        match camera {
            0 => aligned_frame.checked_add(self.left_start()),
            1 => {
                let base = u128::from(aligned_frame) + u128::from(self.right_start());
                let slip = self.slip_at(aligned_frame);
                let raw = if slip >= 0 {
                    base.checked_add(slip as u128)?
                } else {
                    base.checked_sub(u128::from(slip.unsigned_abs()))?
                };
                u64::try_from(raw).ok()
            }
            _ => Some(aligned_frame),
        }
    }

    /// Exact number of aligned output frames available from two recordings.
    pub fn aligned_frame_count(&self, left_total: u64, right_total: u64) -> u64 {
        let (la, ra) = (
            left_total.saturating_sub(self.left_start()),
            right_total.saturating_sub(self.right_start()),
        );
        if la == 0 || ra == 0 {
            return 0;
        }
        if self.drift_ppm == 0.0 {
            return la.min(ra);
        }
        let (mut lo, mut hi) = (0u64, la);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self
                .camera_frame(2, 1, mid)
                .is_some_and(|f| f < right_total)
            {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

pub(crate) fn expect_finite(field: &str, value: f64) -> Result<(), CalibrationError> {
    if !value.is_finite() {
        return Err(CalibrationError::NonFiniteFloat {
            field: field.to_owned(),
            value: format!("{value}"),
        });
    }
    Ok(())
}

pub(crate) fn expect_in_range(
    field: &str,
    value: f64,
    min: f64,
    max: f64,
) -> Result<(), CalibrationError> {
    if !(min..=max).contains(&value) {
        return Err(CalibrationError::OutOfRange {
            field: field.to_owned(),
            value,
            min,
            max,
        });
    }
    Ok(())
}

pub(crate) fn expect_positive(field: &str, value: f64) -> Result<(), CalibrationError> {
    if value <= VALIDATION_EPSILON {
        return Err(CalibrationError::ValueTooSmall {
            field: field.to_owned(),
            value,
            epsilon: VALIDATION_EPSILON,
        });
    }
    Ok(())
}

fn validate_lens(lens: &Lens, index: usize) -> Result<(), CalibrationError> {
    for (field, value) in [("width", lens.width), ("height", lens.height)] {
        if value == 0 {
            return Err(CalibrationError::ZeroDimension {
                index,
                field,
                value,
            });
        }
        if value > MAX_DIM {
            return Err(CalibrationError::DimensionTooLarge {
                index,
                field,
                value,
                max: MAX_DIM,
            });
        }
    }
    for (name, val) in [("fx", lens.fx), ("fy", lens.fy)] {
        let field = format!("lens[{index}].{name}");
        expect_finite(&field, val)?;
        expect_positive(&field, val)?;
    }
    for (name, val) in [("cx", lens.cx), ("cy", lens.cy)] {
        expect_finite(&format!("lens[{index}].{name}"), val)?;
    }
    for (i, &coeff) in lens.distortion.iter().enumerate() {
        expect_finite(&format!("lens[{index}].distortion[{i}]"), coeff)?;
    }
    let corr = format!("lens[{index}].correction");
    expect_finite(&corr, f64::from(lens.correction))?;
    expect_in_range(&corr, f64::from(lens.correction), 0.0, 1.0)
}

/// One source's optical model: intrinsics and Kannala-Brandt 4-coefficient distortion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lens {
    /// Calibration frame width in pixels.
    pub width: u32,
    /// Calibration frame height in pixels.
    pub height: u32,
    /// Focal length along x in pixels.
    pub fx: f64,
    /// Focal length along y in pixels.
    pub fy: f64,
    /// Principal point x in pixels.
    pub cx: f64,
    /// Principal point y in pixels.
    pub cy: f64,
    /// Fisheye KB4 distortion coefficients `[k1, k2, k3, k4]`.
    pub distortion: [f64; 4],
    /// KB4 distortion blend (`1.0` = full KB4, `0.0` = equidistant).
    #[serde(default = "default_correction")]
    pub correction: f32,
}

impl Lens {
    /// Validate a standalone lens's dimensions and optical parameters.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        validate_lens(self, 0)
    }

    /// Rescale intrinsics for a resized image, independently along each axis.
    pub fn rescaled(&self, width: u32, height: u32) -> Result<Self, CalibrationError> {
        for (field, value) in [("width", self.width), ("height", self.height)] {
            if value == 0 {
                return Err(CalibrationError::ZeroDimension {
                    index: 0,
                    field,
                    value,
                });
            }
        }
        let (sx, sy) = (
            f64::from(width) / f64::from(self.width),
            f64::from(height) / f64::from(self.height),
        );
        let lens = Self {
            width,
            height,
            fx: self.fx * sx,
            fy: self.fy * sy,
            cx: self.cx * sx,
            cy: self.cy * sy,
            ..self.clone()
        };
        lens.validate()?;
        Ok(lens)
    }

    /// Fisheye KB4 lens at full correction.
    pub fn fisheye(
        width: u32,
        height: u32,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        distortion: [f64; 4],
    ) -> Self {
        Self {
            width,
            height,
            fx,
            fy,
            cx,
            cy,
            distortion,
            correction: 1.0,
        }
    }

    /// Distortion-free source for pre-stitched mono panorama inputs.
    pub fn flat(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            fx: width as f64 * 0.5,
            fy: width as f64 * 0.5,
            cx: width as f64 * 0.5,
            cy: height as f64 * 0.5,
            distortion: [0.0; 4],
            correction: 1.0,
        }
    }

    /// Aspect ratio (`width / height`), or `1.0` if height is zero.
    pub fn aspect_ratio(&self) -> f32 {
        if self.height == 0 {
            1.0
        } else {
            self.width as f32 / self.height as f32
        }
    }
}

/// Input surface geometry on `S²`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum Projection {
    /// `N >= 1` concentric calibrated cameras with 3D `SO(3)` rotations and weighted seams.
    CameraRig(projection::CameraRig),
    /// Single pre-stitched Generalized Panini master.
    Panini(projection::Panini),
    /// Single pre-stitched Equirectangular spherical stream.
    Equirectangular(projection::Equirectangular),
    /// Single pre-stitched Cylindrical panoramic stream.
    Cylinder(projection::Cylinder),
}

impl Projection {
    /// `CameraRig` parameters, when this is a camera-rig projection.
    pub fn camera_rig(&self) -> Option<&projection::CameraRig> {
        match self {
            Projection::CameraRig(r) => Some(r),
            _ => None,
        }
    }

    /// Mutable [`Self::camera_rig`].
    pub fn camera_rig_mut(&mut self) -> Option<&mut projection::CameraRig> {
        match self {
            Projection::CameraRig(r) => Some(r),
            _ => None,
        }
    }

    pub(crate) fn mono_map(&self) -> Option<projection::SphericalMap> {
        match self {
            Projection::CameraRig(_) => None,
            Projection::Panini(p) => Some(projection::SphericalMap::Panini(*p)),
            Projection::Equirectangular(e) => Some(projection::SphericalMap::Equirectangular(*e)),
            Projection::Cylinder(c) => Some(projection::SphericalMap::Cylinder(*c)),
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Projection::CameraRig(r) => r.name(),
            Projection::Panini(_) => "panini",
            Projection::Equirectangular(_) => "equirectangular",
            Projection::Cylinder(_) => "cylinder",
        }
    }

    /// Number of logical source cameras this projection consumes.
    pub fn camera_count(&self) -> usize {
        match self {
            Projection::CameraRig(r) => r.cameras.len(),
            Projection::Panini(_) | Projection::Equirectangular(_) | Projection::Cylinder(_) => 1,
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_program(&self) -> Option<crate::render::GpuProgram> {
        match self {
            Projection::CameraRig(r) => r.gpu_program(),
            _ => Some(projection::spherical_map::mono_gpu_program()),
        }
    }

    /// Whether this projection has an inter-camera seam (`CameraRig` with `>= 2` cameras).
    pub fn has_seam(&self) -> bool {
        matches!(self, Projection::CameraRig(r) if r.cameras.len() >= 2)
    }

    /// Angular seam blend width in radians (`0.0` when [`Self::has_seam`] is false).
    pub fn blend_width(&self) -> f32 {
        match self {
            Projection::CameraRig(r) if r.cameras.len() >= 2 => r.blend_width_rad,
            _ => 0.0,
        }
    }

    /// Scalar seam bias offset in radians for a 2-camera rig (`cameras[0] - cameras[1]`).
    pub fn seam_offset(&self) -> f32 {
        match self {
            Projection::CameraRig(r) if r.cameras.len() == 2 => {
                (r.cameras[0].seam_bias_rad - r.cameras[1].seam_bias_rad) as f32
            }
            _ => 0.0,
        }
    }
}

impl From<projection::CameraRig> for Projection {
    fn from(v: projection::CameraRig) -> Self {
        Self::CameraRig(v)
    }
}
impl From<projection::Panini> for Projection {
    fn from(v: projection::Panini) -> Self {
        Self::Panini(v)
    }
}
impl From<projection::Equirectangular> for Projection {
    fn from(v: projection::Equirectangular) -> Self {
        Self::Equirectangular(v)
    }
}
impl From<projection::Cylinder> for Projection {
    fn from(v: projection::Cylinder) -> Self {
        Self::Cylinder(v)
    }
}

/// Gravity-leveling and midfield-centering orientation on `S²`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Framing {
    /// Horizontal recentering around world `+Y` in radians.
    #[serde(default)]
    pub yaw: f64,
    /// Rig pitch/tilt in radians (levels the horizon).
    #[serde(default)]
    pub tilt: f64,
    /// Rig roll in radians (removes lateral lean).
    #[serde(default)]
    pub roll: f64,
}

/// Four field-corner observations in source-image space.
///
/// Ordered `[far_left, far_right, near_right, near_left]` when used for
/// rig leveling; convex boundary checks (`Calibration::field_boundary`)
/// accept any corner order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldCorners {
    /// Four source observations forming the field perimeter.
    pub corners: [crate::projection::SourcePoint; 4],
}

/// Provenance metadata recorded when a [`Calibration`] document is saved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationMetadata {
    /// UTC save timestamp (RFC 3339).
    pub saved_at: String,
    /// Software version that saved the calibration.
    pub software_version: String,
    /// Optional lens profile identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_profile_id: Option<String>,
    /// Source footage filenames or paths.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_footage: Vec<String>,
}

/// A prior calibration snapshot preserved in [`Calibration::archive`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchivedCalibration {
    /// UTC archive timestamp (RFC 3339).
    pub archived_at: String,
    /// Provenance metadata from the prior calibration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<CalibrationMetadata>,
    /// Document schema version.
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Per-source optical models.
    pub lenses: Vec<Lens>,
    /// Source projection model.
    pub projection: Projection,
    /// Virtual-camera framing.
    pub framing: Framing,
    /// Temporal sync offset in frames.
    #[serde(default)]
    pub sync_offset: i64,
    /// Relative inter-camera clock drift in ppm.
    #[serde(default)]
    pub sync_drift_ppm: f64,
    /// Optional four-corner field perimeter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_corners: Option<FieldCorners>,
}

impl ArchivedCalibration {
    /// Build a flat archive snapshot from `cal` (omitting any nested `archive`).
    pub fn from_calibration(cal: &Calibration, archived_at: String) -> Self {
        Self {
            archived_at,
            metadata: cal.metadata.clone(),
            schema_version: cal.schema_version,
            lenses: cal.lenses.clone(),
            projection: cal.projection.clone(),
            framing: cal.framing,
            sync_offset: cal.sync_offset,
            sync_drift_ppm: cal.sync_drift_ppm,
            field_corners: cal.field_corners.clone(),
        }
    }
}

/// Canonical, serializable calibration document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// Document schema version (validated against current version `3`).
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Per-source optical models, one per logical camera.
    pub lenses: Vec<Lens>,
    /// Source projection model.
    pub projection: Projection,
    /// Calibrated virtual-camera leveling/centering frame.
    pub framing: Framing,
    /// Temporal sync offset in frames (positive skips right leading frames).
    #[serde(default)]
    pub sync_offset: i64,
    /// Relative inter-camera clock drift in ppm (camera 1 relative to camera 0).
    #[serde(default)]
    pub sync_drift_ppm: f64,
    /// Optional four-corner field perimeter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_corners: Option<FieldCorners>,
    /// Provenance metadata recorded on save.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<CalibrationMetadata>,
    /// Prior calibration snapshots preserved on overwrite (capped at [`MAX_ARCHIVE_ENTRIES`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub archive: Vec<ArchivedCalibration>,
}

impl Calibration {
    /// Assemble a calibration from lenses, projection, and framing.
    pub fn new(lenses: Vec<Lens>, projection: impl Into<Projection>, framing: Framing) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            lenses,
            projection: projection.into(),
            framing,
            sync_offset: 0,
            sync_drift_ppm: 0.0,
            field_corners: None,
            metadata: None,
            archive: Vec::new(),
        }
    }

    /// Derive the validated stereo [`FrameSync`] schedule from `sync_offset` and `sync_drift_ppm`.
    pub fn frame_sync(&self) -> Result<FrameSync, CalibrationError> {
        FrameSync::new(self.sync_offset, self.sync_drift_ppm)
    }

    /// Whether `self` and `other` have identical calibration parameters (ignoring `metadata` and `archive`).
    pub fn same_parameters(&self, other: &Self) -> bool {
        self.schema_version == other.schema_version
            && self.lenses == other.lenses
            && self.projection == other.projection
            && self.framing == other.framing
            && self.sync_offset == other.sync_offset
            && self.sync_drift_ppm == other.sync_drift_ppm
            && self.field_corners == other.field_corners
    }

    /// Load and validate a calibration from a JSON file.
    pub fn from_file(path: &std::path::Path) -> Result<Self, CalibrationLoadError> {
        use std::io::Read;
        let io_err = |source| CalibrationLoadError::Io {
            path: path.display().to_string(),
            source,
        };
        let file = std::fs::File::open(path).map_err(io_err)?;
        let mut json = String::new();
        file.take(MAX_CALIBRATION_FILE_SIZE + 1)
            .read_to_string(&mut json)
            .map_err(io_err)?;
        if json.len() as u64 > MAX_CALIBRATION_FILE_SIZE {
            return Err(CalibrationLoadError::TooLarge {
                size: json.len() as u64,
                max: MAX_CALIBRATION_FILE_SIZE,
            });
        }
        #[derive(Deserialize)]
        struct SchemaHeader {
            #[serde(default)]
            schema_version: Option<u32>,
        }
        let header: SchemaHeader = serde_json::from_str(&json)?;
        if let Some(found) = header.schema_version
            && found != SCHEMA_VERSION
        {
            return Err(CalibrationLoadError::Invalid(
                CalibrationError::UnsupportedSchemaVersion { found },
            ));
        }
        let cal: Self = serde_json::from_str(&json)?;
        cal.validate()?;
        Ok(cal)
    }

    /// Save the calibration to a JSON file (pretty-printed).
    pub fn to_file(&self, path: &std::path::Path) -> Result<(), std::io::Error> {
        std::fs::write(path, self.to_json_pretty())
    }

    /// Serialize to a pretty-printed JSON string.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("Calibration is always serializable")
    }

    /// Validate all parameters before constructing runtime geometry.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(CalibrationError::UnsupportedSchemaVersion {
                found: self.schema_version,
            });
        }
        if self.lenses.is_empty() {
            return Err(CalibrationError::NoLenses);
        }
        if self.lenses.len() != self.projection.camera_count() {
            return Err(CalibrationError::LensCountMismatch {
                projection: self.projection.name(),
                expected: self.projection.camera_count(),
                found: self.lenses.len(),
            });
        }
        for (i, lens) in self.lenses.iter().enumerate() {
            validate_lens(lens, i)?;
        }
        match &self.projection {
            Projection::CameraRig(r) => r.validate(self.lenses.len())?,
            Projection::Panini(p) => p.validate()?,
            Projection::Equirectangular(e) => e.validate()?,
            Projection::Cylinder(c) => c.validate()?,
        }
        for (name, val) in [
            ("framing.yaw", self.framing.yaw),
            ("framing.tilt", self.framing.tilt),
            ("framing.roll", self.framing.roll),
        ] {
            expect_finite(name, val)?;
        }
        self.field_boundary()?;
        if !(-MAX_SYNC_OFFSET_FRAMES..=MAX_SYNC_OFFSET_FRAMES).contains(&self.sync_offset) {
            return Err(CalibrationError::SyncOffsetOutOfRange {
                value: self.sync_offset,
                min: -MAX_SYNC_OFFSET_FRAMES,
                max: MAX_SYNC_OFFSET_FRAMES,
            });
        }
        expect_finite("sync_drift_ppm", self.sync_drift_ppm)?;
        expect_in_range(
            "sync_drift_ppm",
            self.sync_drift_ppm,
            -MAX_SYNC_DRIFT_PPM,
            MAX_SYNC_DRIFT_PPM,
        )
    }
}

/// Errors from loading a calibration file.
#[derive(Debug, Error)]
pub enum CalibrationLoadError {
    /// File I/O error.
    #[error("cannot read calibration file '{path}': {source}")]
    Io {
        /// Path that failed to read.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// File exceeds the maximum allowed size.
    #[error("calibration file too large ({size} bytes, max {max})")]
    TooLarge {
        /// Actual file size in bytes.
        size: u64,
        /// Maximum allowed size.
        max: u64,
    },
    /// JSON parse error.
    #[error("invalid calibration JSON: {0}")]
    Parse(#[from] serde_json::Error),
    /// Calibration values are invalid.
    #[error(transparent)]
    Invalid(#[from] CalibrationError),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_cal() -> Calibration {
        let l = || {
            Lens::fisheye(
                1920,
                1080,
                960.0,
                960.0,
                960.0,
                540.0,
                [-0.02, 0.004, 0.0, 0.0],
            )
        };
        Calibration::new(
            vec![l(), l()],
            projection::CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
            Framing::default(),
        )
    }

    #[test]
    fn json_schema_roundtrip_unknown_duplicate_and_version_rejection() {
        let mut full = valid_cal();
        full.lenses[0].correction = 0.0;
        full.projection.camera_rig_mut().unwrap().blend_width_rad = 0.123;
        full.framing = Framing {
            yaw: -0.07,
            tilt: 0.3,
            roll: -0.12,
        };
        full.sync_offset = 67;
        full.sync_drift_ppm = -37.7;
        full.field_corners = Some(FieldCorners {
            corners: [[1.0 / 11.0, 0.3], [0.7, 0.3], [0.7, 0.7], [1.0 / 11.0, 0.7]].map(
                |position| crate::projection::SourcePoint {
                    camera: 0,
                    position,
                },
            ),
        });
        let val = serde_json::to_value(&full).unwrap();
        assert!(
            !val.as_object().unwrap().contains_key("metadata")
                && !val.as_object().unwrap().contains_key("archive")
        );
        assert_eq!(
            serde_json::from_str::<Calibration>(&full.to_json_pretty()).unwrap(),
            full
        );

        for pv in [
            serde_json::json!({"type": "cylinder", "lon_min": -2.0, "lon_max": 2.0, "v_min": -0.8, "v_max": 0.9}),
            serde_json::json!({"type": "panini", "d": 1.0, "axis_pitch": -0.15, "u_min": -1.5, "u_max": 1.5, "v_min": -0.7, "v_max": 0.5}),
            serde_json::json!({"type": "equirectangular", "lon_min": -1.5, "lon_max": 1.5, "lat_min": -0.7, "lat_max": 0.7}),
        ] {
            let p: Projection = serde_json::from_value(pv.clone()).unwrap();
            assert_eq!(serde_json::to_value(p).unwrap(), pv);
        }
        assert_eq!(
            serde_json::from_value::<Projection>(serde_json::json!({"type": "cylinder"})).unwrap(),
            Projection::Cylinder(Default::default())
        );
        for key in ["focal_length", "sweep_deg", "video_height", "radius"] {
            assert!(
                serde_json::from_value::<Projection>(
                    serde_json::json!({"type": "cylinder", key: 1.0})
                )
                .is_err()
            );
        }
        let mut untagged = serde_json::to_value(valid_cal()).unwrap();
        untagged["projection"]
            .as_object_mut()
            .unwrap()
            .remove("type");
        assert!(serde_json::from_value::<Calibration>(untagged).is_err());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cal.json");
        for (obj, field, typo) in [
            ("/lenses/0", "correction", "corection"),
            ("/projection", "blend_width_rad", "blend_wdith"),
            ("/projection/cameras/0", "rotation", "rotaton"),
            ("/framing", "roll", "rol"),
            ("/field_corners", "corners", "coners"),
        ] {
            let mut v = serde_json::to_value(&full).unwrap();
            let map = v.pointer_mut(obj).unwrap().as_object_mut().unwrap();
            let prev = map.remove(field).unwrap();
            map.insert(typo.into(), prev);
            std::fs::write(&path, serde_json::to_string(&v).unwrap()).unwrap();
            assert!(
                Calibration::from_file(&path)
                    .unwrap_err()
                    .to_string()
                    .contains(typo)
            );
        }
        let raw = serde_json::to_string(&full).unwrap();
        let corners_json =
            serde_json::to_string(&full.field_corners.as_ref().unwrap().corners).unwrap();
        for (field, first) in [
            ("schema_version", "0"),
            ("correction", "0"),
            ("type", "\"cylinder\""),
            ("roll", "0"),
            ("corners", corners_json.as_str()),
        ] {
            let dup = raw.replacen(
                &format!("\"{field}\":"),
                &format!("\"{field}\":{first},\"{field}\":"),
                1,
            );
            std::fs::write(&path, dup).unwrap();
            let err = Calibration::from_file(&path).unwrap_err().to_string();
            assert!(err.contains("duplicate field") && err.contains(field));
        }
        for (ver, json) in [
            (
                2u32,
                r#"{"schema_version":2,"lenses":[],"projection":{"type":"l-shape"}}"#,
            ),
            (
                4,
                r#"{"schema_version":4,"future":true,"projection":{"type":"future"}}"#,
            ),
        ] {
            std::fs::write(&path, json).unwrap();
            assert!(
                matches!(Calibration::from_file(&path), Err(CalibrationLoadError::Invalid(CalibrationError::UnsupportedSchemaVersion { found })) if found == ver)
            );
        }
        for ver in [0, 2, SCHEMA_VERSION + 1] {
            let mut bad = valid_cal();
            bad.schema_version = ver;
            assert!(
                matches!(bad.validate(), Err(CalibrationError::UnsupportedSchemaVersion { found }) if found == ver)
            );
        }
        std::fs::write(&path, r#"{"left_uniforms":{"width":100}}"#).unwrap();
        assert!(matches!(
            Calibration::from_file(&path),
            Err(CalibrationLoadError::Parse(_))
        ));
    }

    #[test]
    fn validation_table_covers_lenses_projection_framing_seam_sync_and_rescale() {
        use crate::projection::SEAM_BIAS_RANGE_RAD;
        valid_cal().validate().unwrap();
        let bad_cases: [fn(&mut Calibration); 11] = [
            |c| c.lenses[0].width = 0,
            |c| c.lenses[1].height = MAX_DIM + 1,
            |c| c.lenses[0].fx = 0.0,
            |c| c.lenses[0].cx = f64::NAN,
            |c| c.framing.yaw = f64::NAN,
            |c| c.projection.camera_rig_mut().unwrap().blend_width_rad = -0.1,
            |c| c.lenses.clear(),
            |c| {
                c.lenses.pop();
            },
            |c| c.projection = Projection::Cylinder(Default::default()),
            |c| c.sync_offset = MAX_SYNC_OFFSET_FRAMES + 1,
            |c| c.sync_offset = i64::MIN,
        ];
        for mutate in bad_cases {
            let mut c = valid_cal();
            mutate(&mut c);
            assert!(c.validate().is_err());
        }
        for ok in [
            *SEAM_BIAS_RANGE_RAD.start(),
            0.0,
            *SEAM_BIAS_RANGE_RAD.end(),
        ] {
            let mut c = valid_cal();
            c.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = ok;
            c.validate().unwrap();
            assert!((c.projection.seam_offset() - ok as f32).abs() < 1e-6);
        }
        for bad in [
            *SEAM_BIAS_RANGE_RAD.start() - 0.01,
            *SEAM_BIAS_RANGE_RAD.end() + 0.01,
            f64::NAN,
        ] {
            let mut c = valid_cal();
            c.projection.camera_rig_mut().unwrap().cameras[0].seam_bias_rad = bad;
            assert!(
                c.validate()
                    .unwrap_err()
                    .to_string()
                    .contains("seam_bias_rad")
            );
        }
        for bad in [
            -MAX_SYNC_DRIFT_PPM - 0.1,
            MAX_SYNC_DRIFT_PPM + 0.1,
            f64::NAN,
            f64::INFINITY,
        ] {
            let mut c = valid_cal();
            c.sync_drift_ppm = bad;
            assert!(c.validate().is_err() && FrameSync::new(0, bad).is_err());
        }
        let mut a = valid_cal();
        a.sync_drift_ppm = -37.7;
        assert!(!a.same_parameters(&valid_cal()));
        let mut l = Lens::fisheye(3840, 2160, 1800.0, 1820.0, 1910.0, 1070.0, [0.03; 4]);
        l.correction = 0.4;
        let sc = l.rescaled(1920, 540).unwrap();
        assert_eq!(
            (
                (sc.width, sc.height),
                (sc.fx, sc.fy),
                (sc.cx, sc.cy),
                sc.correction
            ),
            ((1920, 540), (900.0, 455.0), (955.0, 267.5), 0.4)
        );
        assert_eq!(sc.rescaled(3840, 2160).unwrap(), l);
        assert_eq!(
            Lens::flat(MAX_DIM * 2, MAX_DIM).rescaled(64, 32).unwrap(),
            Lens::flat(64, 32)
        );
        for (w, h) in [(0, 36), (64, 0), (MAX_DIM + 1, 36)] {
            assert!(Lens::flat(64, 36).rescaled(w, h).is_err());
        }
    }

    #[test]
    fn frame_sync_slip_cadence_holds_45_minute_timeline_within_half_frame() {
        const FRAMES_45M: u64 = 45 * 60 * 30;
        for (drift_ppm, offset, step, expected) in [
            (-37.7, 12_i64, 0_u64, vec![13_263_u64, 39_788, 66_313]),
            (37.7, -15_i64, 2_u64, vec![13_263_u64, 39_788, 66_313]),
        ] {
            let sync = FrameSync::new(offset, drift_ppm).unwrap();
            let mut prev_r = sync.camera_frame(2, 1, 0).unwrap();
            let mut slips = Vec::new();
            for n in 1..=FRAMES_45M {
                let (l, r) = (
                    sync.camera_frame(2, 0, n).unwrap(),
                    sync.camera_frame(2, 1, n).unwrap(),
                );
                assert_eq!(l, sync.left_start() + n);
                let delta = r - prev_r;
                if delta != 1 {
                    assert_eq!(delta, step);
                    slips.push(n);
                }
                let ideal = sync.right_start() as f64 + n as f64 * (1.0 + drift_ppm * 1e-6);
                assert!((r as f64 - ideal).abs() <= 0.5 + 1e-9);
                prev_r = r;
            }
            assert_eq!(
                (slips, sync.slip_at(FRAMES_45M)),
                (expected, if drift_ppm < 0.0 { -3 } else { 3 })
            );
        }
        let fast = FrameSync::new(0, 10_000.0).unwrap();
        let slow = FrameSync::new(0, -10_000.0).unwrap();
        assert_eq!(
            (
                fast.camera_frame(2, 1, 50),
                fast.aligned_frame_count(1000, 1000)
            ),
            (Some(51), 990)
        );
        assert_eq!(
            (
                slow.camera_frame(2, 1, 50),
                slow.aligned_frame_count(1000, 995),
                slow.aligned_frame_count(100, 50)
            ),
            (Some(49), 1000, 51)
        );
        assert_eq!(
            (fast.camera_frame(1, 0, 123), fast.camera_frame(3, 1, 123)),
            (Some(123), Some(123))
        );
        assert_eq!(FrameSync::new(0, -0.0).unwrap().drift_ppm().to_bits(), 0);
    }
}
