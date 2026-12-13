//! GUI-specific persisted settings.
//!
//! Persists `GuiSettings` as pretty-printed JSON at the platform's standard
//! user-config directory under `reco/gui.json` (or `$RECO_CONFIG_DIR/gui.json`
//! when overridden):
//! - Linux: `$XDG_CONFIG_HOME/reco/gui.json` (default `~/.config/reco/`)
//! - macOS: `~/Library/Application Support/reco/gui.json`
//! - Windows: `%APPDATA%\reco\gui.json`

use std::path::PathBuf;

use serde::{Deserialize, Serialize, de::DeserializeOwned};

/// Errors from settings persistence.
#[derive(Debug, Clone)]
enum SettingsError {
    /// Filesystem error reading, writing, or creating a settings file.
    Io {
        kind: std::io::ErrorKind,
        message: String,
    },
    /// JSON (de)serialization error.
    Serialize(String),
    /// Namespace contained characters outside `[a-z0-9_-]`.
    BadNamespace { namespace: String },
    /// Could not resolve the platform config directory.
    NoConfigDir,
}

impl std::fmt::Display for SettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { message, .. } => write!(f, "settings I/O: {message}"),
            Self::Serialize(msg) => write!(f, "settings serialize: {msg}"),
            Self::BadNamespace { namespace } => {
                write!(
                    f,
                    "invalid settings namespace {namespace:?}: must match [a-z0-9_-]+"
                )
            }
            Self::NoConfigDir => write!(f, "cannot resolve config directory"),
        }
    }
}

impl std::error::Error for SettingsError {}

impl From<std::io::Error> for SettingsError {
    fn from(e: std::io::Error) -> Self {
        Self::Io {
            kind: e.kind(),
            message: e.to_string(),
        }
    }
}

impl From<serde_json::Error> for SettingsError {
    fn from(e: serde_json::Error) -> Self {
        Self::Serialize(e.to_string())
    }
}

fn config_dir() -> Result<PathBuf, SettingsError> {
    if let Some(override_path) = std::env::var_os("RECO_CONFIG_DIR") {
        return Ok(PathBuf::from(override_path));
    }
    let dirs = directories::ProjectDirs::from("", "", "reco").ok_or(SettingsError::NoConfigDir)?;
    Ok(dirs.config_dir().to_path_buf())
}

fn validate_namespace(namespace: &str) -> Result<(), SettingsError> {
    if namespace.is_empty()
        || !namespace
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        return Err(SettingsError::BadNamespace {
            namespace: namespace.to_string(),
        });
    }
    Ok(())
}

fn settings_path(namespace: &str) -> Result<PathBuf, SettingsError> {
    validate_namespace(namespace)?;
    let dir = config_dir()?;
    if !dir.exists() {
        std::fs::create_dir_all(&dir)?;
    }
    Ok(dir.join(format!("{namespace}.json")))
}

fn load_namespace<T: DeserializeOwned>(namespace: &str) -> Result<T, SettingsError> {
    let path = settings_path(namespace)?;
    let bytes = std::fs::read(&path)?;
    let value = serde_json::from_slice(&bytes)?;
    Ok(value)
}

fn load_or_default<T: DeserializeOwned + Default>(namespace: &str) -> T {
    match load_namespace::<T>(namespace) {
        Ok(v) => v,
        Err(SettingsError::Io {
            kind: std::io::ErrorKind::NotFound,
            ..
        }) => T::default(),
        Err(e) => {
            log::warn!("settings({namespace}): falling back to defaults after load error: {e}");
            T::default()
        }
    }
}

fn save_namespace<T: Serialize>(namespace: &str, value: &T) -> Result<(), SettingsError> {
    let path = settings_path(namespace)?;
    let bytes = serde_json::to_vec_pretty(value)?;

    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

/// Recently-used file paths, capped at a configurable length.
///
/// Ordered most-recent-first. [`push`](Self::push) deduplicates so a
/// repeat entry moves to the front rather than piling up.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentFiles {
    entries: Vec<PathBuf>,
    #[serde(default = "default_max")]
    max: usize,
}

fn default_max() -> usize {
    8
}

impl Default for RecentFiles {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            max: default_max(),
        }
    }
}

impl RecentFiles {
    /// Create a new MRU ring with the given capacity.
    #[cfg(test)]
    fn new(max: usize) -> Self {
        Self {
            entries: Vec::new(),
            max: max.max(1),
        }
    }

    /// Insert a path at the front, deduplicating and trimming to capacity.
    pub fn push(&mut self, path: PathBuf) {
        self.entries.retain(|p| p != &path);
        self.entries.insert(0, path);
        if self.entries.len() > self.max {
            self.entries.truncate(self.max);
        }
    }

    /// Clear all entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Borrow the entries, most-recent-first.
    pub fn entries(&self) -> &[PathBuf] {
        &self.entries
    }

    /// Number of entries currently held.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the list is empty.
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Reco-gui's on-disk settings. Stored at `<config>/reco/gui.json`.
///
/// All fields carry `#[serde(default)]` so adding new fields in future
/// releases does not invalidate existing settings files - missing
/// fields just fall back to the `Default` impl's value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuiSettings {
    /// Most recently opened left camera videos.
    #[serde(default)]
    pub recent_left: RecentFiles,
    /// Most recently opened right camera videos.
    #[serde(default)]
    pub recent_right: RecentFiles,
    /// Most recently loaded calibration JSON files.
    #[serde(default)]
    pub recent_calibration: RecentFiles,

    /// Default export codec (`"h264"`, `"hevc"`, `"av1"`).
    #[serde(default = "default_codec")]
    pub default_codec: String,
    /// Default export quality (`"fast"`, `"balanced"`, `"high"`).
    #[serde(default = "default_quality")]
    pub default_quality: String,
    /// Default seam blend width used when the export dialog opens.
    #[serde(default = "default_blend_width")]
    pub default_blend_width: f32,

    /// Last chosen AI model path (YOLOv26n, RF-DETR, etc.) so the
    /// export dialog doesn't force the user to pick it every time.
    #[serde(default)]
    pub ai_model_path: Option<PathBuf>,

    /// Recording codec preference (h264, hevc, av1).
    #[serde(default = "default_codec")]
    pub recording_codec: String,

    /// Recording quality preference (fast, balanced, high).
    #[serde(default = "default_quality")]
    pub recording_quality: String,

    /// Default folder for preview recordings. `None` means "same
    /// directory as the source video".
    #[serde(default)]
    pub recording_folder: Option<PathBuf>,

    /// Preview aspect ratio mode (auto, 16:9, 4:3, 21:9).
    #[serde(default = "default_preview_aspect")]
    pub preview_aspect: String,

    /// Opt-in anonymous telemetry. Default false - no data sent until
    /// the user explicitly enables it in preferences.
    #[serde(default)]
    pub telemetry_enabled: bool,

    /// Persistent anonymous client ID for telemetry. Generated once on
    /// first enable, never reset. UUID v4, no PII.
    #[serde(default)]
    pub telemetry_client_id: Option<String>,

    /// Dark mode preference. Default true.
    #[serde(default = "default_dark_mode")]
    pub dark_mode: bool,
}

fn default_dark_mode() -> bool {
    true
}

fn default_codec() -> String {
    "h264".into()
}
fn default_quality() -> String {
    "balanced".into()
}
fn default_blend_width() -> f32 {
    0.05
}
fn default_preview_aspect() -> String {
    "auto".into()
}

impl Default for GuiSettings {
    fn default() -> Self {
        Self {
            recent_left: RecentFiles::default(),
            recent_right: RecentFiles::default(),
            recent_calibration: RecentFiles::default(),
            default_codec: default_codec(),
            default_quality: default_quality(),
            default_blend_width: default_blend_width(),
            ai_model_path: None,
            recording_codec: default_codec(),
            recording_quality: default_quality(),
            recording_folder: None,
            preview_aspect: default_preview_aspect(),
            telemetry_enabled: false,
            telemetry_client_id: None,
            dark_mode: true,
        }
    }
}

/// Namespace used under the reco config directory. All reco-gui
/// settings live at `<config>/reco/gui.json`.
const NAMESPACE: &str = "gui";

impl GuiSettings {
    /// Load settings from disk. Missing or malformed files fall back
    /// to defaults (logged, never fatal).
    pub fn load() -> Self {
        load_or_default::<GuiSettings>(NAMESPACE)
    }

    /// Persist settings atomically. Errors are logged and swallowed so a
    /// failure to save preferences never blocks user work.
    pub fn save(&self) {
        if let Err(e) = save_namespace(NAMESPACE, self) {
            log::warn!("failed to save GUI settings: {e}");
        }
    }

    /// Convenience: push a newly-picked left video into MRU and save.
    pub fn push_left(&mut self, path: PathBuf) {
        self.recent_left.push(path);
        self.save();
    }

    /// Convenience: push a newly-picked right video into MRU and save.
    pub fn push_right(&mut self, path: PathBuf) {
        self.recent_right.push(path);
        self.save();
    }

    /// Convenience: push a newly-loaded calibration file into MRU and save.
    pub fn push_calibration(&mut self, path: PathBuf) {
        self.recent_calibration.push(path);
        self.save();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[derive(Serialize, Deserialize, PartialEq, Debug, Default)]
    struct DummySettings {
        flag: bool,
        count: u32,
        name: String,
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct ConfigDirOverride {
        _dir: tempfile::TempDir,
        _guard: std::sync::MutexGuard<'static, ()>,
    }

    impl ConfigDirOverride {
        fn new() -> Self {
            let guard = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let dir = tempdir().unwrap();
            // SAFETY: ENV_LOCK serializes all RECO_CONFIG_DIR mutations in tests.
            unsafe { std::env::set_var("RECO_CONFIG_DIR", dir.path()) };
            Self {
                _dir: dir,
                _guard: guard,
            }
        }
    }

    impl Drop for ConfigDirOverride {
        fn drop(&mut self) {
            // SAFETY: see ConfigDirOverride::new.
            unsafe { std::env::remove_var("RECO_CONFIG_DIR") };
        }
    }

    #[test]
    fn defaults_and_partial_json_roundtrip() {
        let defaults = GuiSettings::default();
        assert_eq!(defaults.default_codec, "h264");
        assert_eq!(defaults.default_quality, "balanced");
        assert!((defaults.default_blend_width - 0.05).abs() < 1e-6);
        assert!(defaults.recent_left.is_empty());

        let from_empty: GuiSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty.default_codec, defaults.default_codec);
        assert_eq!(from_empty.default_quality, defaults.default_quality);
        assert!((from_empty.default_blend_width - defaults.default_blend_width).abs() < 1e-6);
        assert!(from_empty.recent_left.is_empty());

        let partial: GuiSettings = serde_json::from_str(r#"{ "default_codec": "hevc" }"#).unwrap();
        assert_eq!(partial.default_codec, "hevc");
        assert_eq!(partial.default_quality, "balanced");
        assert!(partial.recent_left.is_empty());
    }

    #[test]
    fn round_trip_save_load() {
        let _guard = ConfigDirOverride::new();
        let expected = DummySettings {
            flag: true,
            count: 42,
            name: "test".into(),
        };
        save_namespace("round_trip_test", &expected).unwrap();
        let loaded: DummySettings = load_namespace("round_trip_test").unwrap();
        assert_eq!(expected, loaded);
    }

    #[test]
    fn load_or_default_on_missing() {
        let _guard = ConfigDirOverride::new();
        let v: DummySettings = load_or_default("nonexistent_ns_xxxx");
        assert_eq!(v, DummySettings::default());
    }

    #[test]
    fn bad_namespace_rejected() {
        assert!(matches!(
            save_namespace("has space", &DummySettings::default()),
            Err(SettingsError::BadNamespace { .. })
        ));
        assert!(matches!(
            save_namespace("../etc", &DummySettings::default()),
            Err(SettingsError::BadNamespace { .. })
        ));
        assert!(matches!(
            save_namespace("UPPER", &DummySettings::default()),
            Err(SettingsError::BadNamespace { .. })
        ));
        assert!(matches!(
            save_namespace("", &DummySettings::default()),
            Err(SettingsError::BadNamespace { .. })
        ));
    }

    #[test]
    fn recent_files_dedup_caps_and_clears() {
        let mut mru = RecentFiles::new(3);
        mru.push(PathBuf::from("/a"));
        mru.push(PathBuf::from("/b"));
        mru.push(PathBuf::from("/c"));
        mru.push(PathBuf::from("/b"));
        assert_eq!(
            mru.entries(),
            &[
                PathBuf::from("/b"),
                PathBuf::from("/c"),
                PathBuf::from("/a"),
            ]
        );
        assert_eq!(mru.len(), 3);
        mru.push(PathBuf::from("/d"));
        assert_eq!(
            mru.entries(),
            &[
                PathBuf::from("/d"),
                PathBuf::from("/b"),
                PathBuf::from("/c"),
            ]
        );
        mru.clear();
        assert!(mru.is_empty());
    }
}
