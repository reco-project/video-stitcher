//! Own the process-wide profiler for the lifetime of a CLI command.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, bail};
use tracing::level_filters::LevelFilter;
use tracing_chrome::FlushGuard;
use tracing_subscriber::{
    EnvFilter, Layer, Registry, filter::Targets, fmt, layer::Layered, prelude::*, reload,
};

/// Environment variable overriding the Perfetto / Chrome trace output path.
pub(super) const TRACE_PATH_ENV: &str = "RECO_TRACE_PATH";
const DEFAULT_TRACE_PATH: &str = "reco-trace.json";
const MAX_SYMLINK_HOPS: usize = 40;
const MAX_FFMPEG_PROTOCOL_DEPTH: usize = 8;

type BoxedLayer = Box<dyn Layer<Registry> + Send + Sync>;
type ReloadedLayers = reload::Layer<Option<BoxedLayer>, Registry>;

/// Disables tracing and detaches all layers before the trace writer is flushed and joined.
#[must_use]
pub(super) struct Guard {
    global_filter: reload::Handle<LevelFilter, Layered<ReloadedLayers, Registry>>,
    layers: reload::Handle<Option<BoxedLayer>, Registry>,
    _flush: FlushGuard,
}

impl Drop for Guard {
    fn drop(&mut self) {
        // Native and thread-local destructors may log after Rust TLS is torn down
        // (`fmt::Layer` accesses thread-local `BUF` and panics after TLS destruction).
        // Disable the complete subscriber and detach both layers before `_flush` joins.
        log::set_max_level(log::LevelFilter::Off);
        let _ = self.global_filter.reload(LevelFilter::OFF);
        let _ = self.layers.reload(None);
    }
}

/// Resolve the trace output path from `RECO_TRACE_PATH`, defaulting to `reco-trace.json`.
pub(super) fn trace_path() -> PathBuf {
    std::env::var_os(TRACE_PATH_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_TRACE_PATH))
}

/// Command inputs, outputs, directories, and derived targets that a profiling trace must never
/// collide with or overwrite.
#[derive(Default)]
pub(super) struct ProtectedPaths {
    /// Exact files (or symlink targets) the trace path must not collide with.
    pub(super) files: Vec<PathBuf>,
    /// Directories the trace path must not equal or reside within.
    pub(super) directories: Vec<PathBuf>,
    /// Targets persisted via `reco_io::calibration_archive::save_with_archive`, whose sibling
    /// atomic temporary files (`.{stem}.{pid}.{seq}.tmp`) are also protected.
    pub(super) atomic_save_targets: Vec<PathBuf>,
}

impl ProtectedPaths {
    fn push_unique_file(&mut self, path: PathBuf) {
        if !path.as_os_str().is_empty() && !self.files.contains(&path) {
            self.files.push(path);
        }
    }

    /// Protect a literal filesystem path without stripping `file:` prefixes.
    pub(super) fn push_literal(&mut self, path: impl Into<PathBuf>) {
        self.push_unique_file(path.into());
    }

    /// Protect an FFmpeg-opened file or URL without trimming whitespace:
    /// - skips recognized non-`file` network URI schemes (e.g. `rtsp://`, `http://`),
    /// - preserves the literal path,
    /// - expands compound FFmpeg `concat:` / `concatf:` / `subfile:` inputs recursively,
    /// - iteratively strips `file:` / case-insensitive `FILE:` prefixes (so `file:file:clip.mp4`
    ///   protects `file:file:clip.mp4`, `file:clip.mp4`, and `clip.mp4`), and
    /// - protects both FFmpeg's verbatim `file:`-stripped path (e.g. `//localhost/...`) and
    ///   the normalized RFC 8089 local path (`/...` or Windows drive path).
    pub(super) fn push_ffmpeg_path(&mut self, raw: &str) {
        self.push_ffmpeg_path_inner(raw, 0);
    }

    fn push_ffmpeg_path_inner(&mut self, raw: &str, depth: usize) {
        if raw.is_empty()
            || depth > MAX_FFMPEG_PROTOCOL_DEPTH
            || has_non_file_uri_scheme(raw)
            || has_non_file_uri_scheme(raw.trim())
        {
            return;
        }
        self.push_unique_file(PathBuf::from(raw));

        if let Some(rest) = strip_ascii_prefix_ignore_case(raw, "concat:") {
            for member in rest.split('|') {
                if !member.is_empty() {
                    self.push_ffmpeg_path_inner(member, depth + 1);
                }
            }
            return;
        }
        if let Some(rest) = strip_ascii_prefix_ignore_case(raw, "concatf:") {
            self.push_ffmpeg_path_inner(rest, depth + 1);
            return;
        }
        if let Some(rest) = strip_ascii_prefix_ignore_case(raw, "subfile:") {
            self.push_ffmpeg_path_inner(rest, depth + 1);
            return;
        }
        if strip_ascii_prefix_ignore_case(raw, "subfile,").is_some()
            && let Some((_, inner)) = raw.split_once(",,:")
        {
            self.push_ffmpeg_path_inner(inner, depth + 1);
            return;
        }

        let mut current = raw;
        while let Some(rest) = strip_ascii_prefix_ignore_case(current, "file:") {
            if rest.is_empty()
                || has_non_file_uri_scheme(rest)
                || has_non_file_uri_scheme(rest.trim())
            {
                break;
            }
            // FFmpeg's `file:` protocol strips `file:` verbatim (including `//localhost/...`).
            self.push_unique_file(PathBuf::from(rest));
            if strip_ascii_prefix_ignore_case(rest, "concat:").is_some()
                || strip_ascii_prefix_ignore_case(rest, "concatf:").is_some()
                || strip_ascii_prefix_ignore_case(rest, "subfile:").is_some()
                || strip_ascii_prefix_ignore_case(rest, "subfile,").is_some()
            {
                self.push_ffmpeg_path_inner(rest, depth + 1);
                break;
            }
            if let Some(after_slashes) = rest.strip_prefix("//") {
                if let Some(tail) = strip_ascii_prefix_ignore_case(after_slashes, "localhost/") {
                    if !tail.is_empty() {
                        let local = format!("/{tail}");
                        let local = strip_windows_file_url_slash(&local);
                        if !local.is_empty() && local != "/" {
                            self.push_unique_file(PathBuf::from(local));
                        }
                    }
                } else if after_slashes.starts_with('/') {
                    let local = strip_windows_file_url_slash(after_slashes);
                    if !local.is_empty() && local != "/" {
                        self.push_unique_file(PathBuf::from(local));
                    }
                }
            }
            current = rest;
        }
    }

    fn push_ffmpeg_from_path(&mut self, path: &Path) {
        if let Some(raw) = path.to_str() {
            self.push_ffmpeg_path(raw);
        } else {
            self.push_unique_file(path.to_path_buf());
        }
    }

    /// Protect `SourceSpec`-parsed inputs (`Stitch` and `Preview`), expanding FFmpeg `file:`
    /// prefixes even after `SourceSpec::parse_inputs` and falling back segment-by-segment when
    /// the full input list is partially invalid.
    pub(super) fn push_source_inputs(&mut self, inputs: &[String]) {
        if let Ok(spec) = reco_io::SourceSpec::parse_inputs(inputs) {
            for path in spec.file_paths() {
                self.push_ffmpeg_from_path(path);
            }
        }
        for raw in inputs {
            let trimmed_entry = raw.trim();
            // Skip full network URLs before `;` splitting so URL path parameters such as
            // `rtsp://camera.invalid/live;crates` are never split into fake local paths.
            if trimmed_entry.is_empty() || has_non_file_uri_scheme(trimmed_entry) {
                continue;
            }
            for raw_seg in raw.split(';') {
                let trimmed = raw_seg.trim();
                if trimmed.is_empty() || has_non_file_uri_scheme(trimmed) {
                    continue;
                }
                if let Ok(file_input) = trimmed.parse::<reco_io::FileInput>() {
                    for path in file_input.segments() {
                        self.push_ffmpeg_from_path(path);
                    }
                }
                self.push_ffmpeg_path(trimmed);
                if raw_seg != trimmed && !has_non_file_uri_scheme(raw_seg) {
                    self.push_ffmpeg_path(raw_seg);
                }
            }
        }
    }

    /// Protect a directory itself and every path resolving inside it.
    pub(super) fn push_directory(&mut self, dir: impl Into<PathBuf>) {
        let dir = dir.into();
        if !dir.as_os_str().is_empty() && !self.directories.contains(&dir) {
            self.directories.push(dir);
        }
    }

    /// Protect a `--model` file or bundle directory (such as NCNN `model.ncnn.{param,bin}`)
    /// and its sibling `.labels` sidecar (`model.with_extension("labels")`).
    pub(super) fn push_model(&mut self, model: impl Into<PathBuf>) {
        let model = model.into();
        self.push_literal(&model);
        self.push_directory(&model);
        if model.is_dir() {
            self.push_literal(model.join("model.ncnn.param"));
            self.push_literal(model.join("model.ncnn.bin"));
        }
        let labels = model.with_extension("labels");
        if labels != model {
            self.push_literal(labels);
        }
    }

    /// Protect a target saved with `save_with_archive` and its sibling atomic temp files.
    pub(super) fn push_atomic_save_target(&mut self, target: impl Into<PathBuf>) {
        let target = target.into();
        self.push_unique_file(target.clone());
        if !self.atomic_save_targets.contains(&target) {
            self.atomic_save_targets.push(target);
        }
    }
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    debug_assert!(prefix.is_ascii());
    let head = s.as_bytes().get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix.as_bytes())
        .then(|| &s[prefix.len()..])
}

fn strip_windows_file_url_slash(path: &str) -> &str {
    let bytes = path.as_bytes();
    if bytes.len() >= 4
        && bytes[0] == b'/'
        && bytes[1].is_ascii_alphabetic()
        && bytes[2] == b':'
        && (bytes[3] == b'/' || bytes[3] == b'\\')
    {
        &path[1..]
    } else {
        path
    }
}

fn extract_uri_scheme(raw: &str) -> Option<&str> {
    let idx = raw.find("://")?;
    if idx < 2 {
        return None;
    }
    let bytes = &raw.as_bytes()[..idx];
    if bytes[0].is_ascii_alphabetic()
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        Some(&raw[..idx])
    } else {
        None
    }
}

fn has_non_file_uri_scheme(raw: &str) -> bool {
    extract_uri_scheme(raw).is_some_and(|scheme| !scheme.eq_ignore_ascii_case("file"))
}

/// Format a path for diagnostics while redacting embedded URI credentials
/// (`scheme://user:pass@host/...` -> `scheme://***@host/...`).
fn format_path_redacted(path: &Path) -> String {
    let raw = path.to_string_lossy();
    if let Some(scheme) = extract_uri_scheme(&raw) {
        let authority_start = scheme.len() + "://".len();
        let rest = &raw[authority_start..];
        let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        if let Some(at_pos) = authority.rfind('@') {
            return format!("{}://***@{}", &raw[..scheme.len()], &rest[at_pos + 1..]);
        }
    }
    raw.into_owned()
}

enum OwnedComponent {
    Prefix(OsString),
    RootDir,
    CurDir,
    ParentDir,
    Normal(OsString),
}

impl From<Component<'_>> for OwnedComponent {
    fn from(comp: Component<'_>) -> Self {
        match comp {
            Component::Prefix(prefix) => Self::Prefix(prefix.as_os_str().to_os_string()),
            Component::RootDir => Self::RootDir,
            Component::CurDir => Self::CurDir,
            Component::ParentDir => Self::ParentDir,
            Component::Normal(name) => Self::Normal(name.to_os_string()),
        }
    }
}

/// Resolve a potentially non-existent path step-by-step from root/CWD so symlinked parents
/// are expanded before any subsequent `..` component is folded.
fn resolve_for_collision(path: &Path) -> Option<PathBuf> {
    if path.as_os_str().is_empty() {
        return None;
    }
    let abs = std::path::absolute(path).ok()?;
    let mut queue: VecDeque<OwnedComponent> = abs.components().map(OwnedComponent::from).collect();
    let mut resolved = PathBuf::new();
    let mut hops = 0usize;

    while let Some(comp) = queue.pop_front() {
        match comp {
            OwnedComponent::Prefix(prefix) => {
                resolved.push(prefix);
            }
            OwnedComponent::RootDir => {
                resolved.push(Component::RootDir.as_os_str());
                if let Ok(canon) = std::fs::canonicalize(&resolved) {
                    resolved = canon;
                }
            }
            OwnedComponent::CurDir => {}
            OwnedComponent::ParentDir => {
                resolved.pop();
            }
            OwnedComponent::Normal(name) => {
                resolved.push(name);
                match std::fs::symlink_metadata(&resolved) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        if hops >= MAX_SYMLINK_HOPS {
                            return None;
                        }
                        hops += 1;
                        let target = std::fs::read_link(&resolved).ok()?;
                        let target_comps: Vec<OwnedComponent> =
                            target.components().map(OwnedComponent::from).collect();
                        match target_comps.first() {
                            Some(OwnedComponent::Prefix(_)) => {
                                resolved.clear();
                            }
                            Some(OwnedComponent::RootDir) => {
                                let prefix = resolved.components().next().and_then(|c| match c {
                                    Component::Prefix(p) => Some(p.as_os_str().to_os_string()),
                                    _ => None,
                                });
                                resolved.clear();
                                if let Some(p) = prefix {
                                    resolved.push(p);
                                }
                            }
                            _ => {
                                resolved.pop();
                            }
                        }
                        for tc in target_comps.into_iter().rev() {
                            queue.push_front(tc);
                        }
                    }
                    Ok(_) => {
                        if let Ok(canon) = std::fs::canonicalize(&resolved) {
                            resolved = canon;
                        }
                    }
                    Err(_) => {}
                }
            }
        }
    }
    Some(resolved)
}

#[cfg(any(target_os = "windows", target_os = "macos", test))]
fn fold_path_components(path: &Path) -> Vec<String> {
    path.components()
        .map(|c| c.as_os_str().to_string_lossy().to_lowercase())
        .collect()
}

fn resolved_paths_equal(first: &Path, second: &Path) -> bool {
    if first == second {
        return true;
    }
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        fold_path_components(first) == fold_path_components(second)
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        false
    }
}

fn resolved_path_starts_with(path: &Path, dir: &Path) -> bool {
    if path.starts_with(dir) {
        return true;
    }
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        let p = fold_path_components(path);
        let d = fold_path_components(dir);
        p.len() >= d.len() && p[..d.len()] == d[..]
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        false
    }
}

#[cfg(unix)]
fn is_same_file_nonblocking(first: &Path, second: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    // Compare `(st_dev, st_ino)` via `stat(2)` without calling `open(2)` so named pipes
    // (FIFOs) never block startup validation.
    let (Ok(a), Ok(b)) = (std::fs::metadata(first), std::fs::metadata(second)) else {
        return false;
    };
    a.dev() == b.dev() && a.ino() == b.ino()
}

#[cfg(not(unix))]
fn is_same_file_nonblocking(first: &Path, second: &Path) -> bool {
    same_file::is_same_file(first, second).unwrap_or(false)
}

#[cfg(unix)]
fn opened_file_matches_path(file: &std::fs::File, other: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let (Ok(a), Ok(b)) = (file.metadata(), std::fs::metadata(other)) else {
        return false;
    };
    a.dev() == b.dev() && a.ino() == b.ino()
}

#[cfg(not(unix))]
fn opened_file_matches_path(file: &std::fs::File, other: &Path) -> bool {
    let Ok(cloned) = file.try_clone() else {
        return false;
    };
    let (Ok(a), Ok(b)) = (
        same_file::Handle::from_file(cloned),
        same_file::Handle::from_path(other),
    ) else {
        return false;
    };
    a == b
}

fn paths_collide(first: &Path, second: &Path) -> bool {
    if first == second || is_same_file_nonblocking(first, second) {
        return true;
    }
    resolve_for_collision(first)
        .zip(resolve_for_collision(second))
        .is_some_and(|(a, b)| resolved_paths_equal(&a, &b))
}

fn path_is_inside_dir(path: &Path, dir: &Path) -> bool {
    if paths_collide(path, dir) {
        return true;
    }
    resolve_for_collision(path)
        .zip(resolve_for_collision(dir))
        .is_some_and(|(resolved_path, resolved_dir)| {
            resolved_path_starts_with(&resolved_path, &resolved_dir)
        })
}

fn collides_with_atomic_temp_sibling(trace: &Path, target: &Path) -> bool {
    let Some(resolved_trace) = resolve_for_collision(trace) else {
        return false;
    };
    let target_parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let Some(resolved_target_parent) = resolve_for_collision(target_parent) else {
        return false;
    };
    let Some(trace_parent) = resolved_trace.parent() else {
        return false;
    };
    if !resolved_paths_equal(trace_parent, &resolved_target_parent) {
        return false;
    }
    let Some(trace_name) = resolved_trace.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("calibration");
    let prefix = format!(".{stem}.");
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let middle = {
        let folded_name = trace_name.to_lowercase();
        let folded_prefix = prefix.to_lowercase();
        folded_name
            .strip_prefix(&folded_prefix)
            .and_then(|s| s.strip_suffix(".tmp"))
            .map(str::to_owned)
    };
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let middle = trace_name
        .strip_prefix(&prefix)
        .and_then(|s| s.strip_suffix(".tmp"))
        .map(str::to_owned);
    let Some(middle) = middle else {
        return false;
    };
    let Some((pid, seq)) = middle.split_once('.') else {
        return false;
    };
    !pid.is_empty()
        && !seq.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && seq.bytes().all(|b| b.is_ascii_digit())
}

fn validate_trace_path(trace: &Path, protected: &ProtectedPaths) -> anyhow::Result<()> {
    if trace.is_symlink() && !trace.exists() {
        bail!(
            "profiling trace path {} is a dangling symlink",
            format_path_redacted(trace)
        );
    }
    for other in &protected.files {
        if paths_collide(trace, other) {
            bail!(
                "profiling trace path {} must be distinct from command inputs and outputs ({})",
                format_path_redacted(trace),
                format_path_redacted(other)
            );
        }
    }
    for dir in &protected.directories {
        if path_is_inside_dir(trace, dir) {
            bail!(
                "profiling trace path {} must be distinct from command directory ({})",
                format_path_redacted(trace),
                format_path_redacted(dir)
            );
        }
    }
    for target in &protected.atomic_save_targets {
        if collides_with_atomic_temp_sibling(trace, target) {
            bail!(
                "profiling trace path {} must be distinct from temporary output for {}",
                format_path_redacted(trace),
                format_path_redacted(target)
            );
        }
    }
    Ok(())
}

/// Unlink a newly created trace file only when `path` still refers to the exact non-symlink
/// entry created by `file`; if a parent symlink was retargeted concurrently, leave the new
/// target untouched.
fn safe_remove_created_trace(file: std::fs::File, path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let same_entry = match (file.metadata(), std::fs::symlink_metadata(path)) {
            (Ok(opened), Ok(entry)) if !entry.file_type().is_symlink() => {
                opened.dev() == entry.dev() && opened.ino() == entry.ino()
            }
            _ => false,
        };
        drop(file);
        if same_entry {
            let _ = std::fs::remove_file(path);
        }
    }
    #[cfg(not(unix))]
    {
        let same_entry = !path.is_symlink() && opened_file_matches_path(&file, path);
        drop(file);
        if same_entry {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn verify_opened_trace_file(
    file: std::fs::File,
    created_new: bool,
    path: &Path,
    protected: &ProtectedPaths,
) -> anyhow::Result<std::fs::File> {
    let mut collision = None;
    for other in &protected.files {
        if opened_file_matches_path(&file, other) {
            collision = Some(format!(
                "profiling trace path {} must be distinct from command inputs and outputs ({})",
                format_path_redacted(path),
                format_path_redacted(other)
            ));
            break;
        }
    }
    if collision.is_none() {
        for dir in &protected.directories {
            if opened_file_matches_path(&file, dir) {
                collision = Some(format!(
                    "profiling trace path {} must be distinct from command directory ({})",
                    format_path_redacted(path),
                    format_path_redacted(dir)
                ));
                break;
            }
        }
    }
    if collision.is_none()
        && let Err(err) = validate_trace_path(path, protected)
    {
        collision = Some(err.to_string());
    }
    if let Some(message) = collision {
        if created_new {
            safe_remove_created_trace(file, path);
        } else {
            drop(file);
        }
        bail!("{message}");
    }
    Ok(file)
}

/// Open the profiling trace destination without truncating until post-open identity checks
/// confirm it does not alias any protected path (closing case-insensitive volume and TOCTOU
/// gaps).
fn open_trace_file(path: &Path, protected: &ProtectedPaths) -> anyhow::Result<std::fs::File> {
    open_trace_file_with_hook(path, protected, || {})
}

fn open_trace_file_with_hook(
    path: &Path,
    protected: &ProtectedPaths,
    after_open: impl FnOnce(),
) -> anyhow::Result<std::fs::File> {
    validate_trace_path(path, protected)?;
    let (file, created_new) = match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
    {
        Ok(file) => (file, true),
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            let file = std::fs::OpenOptions::new()
                .write(true)
                .truncate(false)
                .open(path)
                .with_context(|| {
                    format!("create profiling trace {}", format_path_redacted(path))
                })?;
            (file, false)
        }
        Err(err) => {
            return Err(err)
                .with_context(|| format!("create profiling trace {}", format_path_redacted(path)));
        }
    };
    after_open();
    let file = verify_opened_trace_file(file, created_new, path, protected)?;
    if !created_new && file.metadata().is_ok_and(|meta| meta.is_file()) {
        file.set_len(0)
            .with_context(|| format!("truncate profiling trace {}", format_path_redacted(path)))?;
    }
    Ok(file)
}

/// Start tracing after argument parsing, composing `ChromeLayer` alongside the
/// standard `fmt` layer and `LogTracer` bridge so `log::*` diagnostics remain visible.
pub(super) fn init(json_stdout: bool, protected: &ProtectedPaths) -> anyhow::Result<Guard> {
    let path = trace_path();
    let writer = open_trace_file(&path, protected)?;
    let (chrome_layer, flush) = tracing_chrome::ChromeLayerBuilder::new()
        .writer(writer)
        .include_args(true)
        .build();

    // Record INFO+ spans/events (including profile_scope! and bridged log::info!)
    // plus hardware GPU pass timestamp events, while excluding noisy wgpu/naga debug logs.
    let chrome_filter = Targets::new()
        .with_default(LevelFilter::INFO)
        .with_target("reco::gpu_timing", LevelFilter::DEBUG);

    let default_filter = if json_stdout {
        "warn"
    } else {
        "info,ort::logging=warn"
    };
    let fmt_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_filter));

    let combined: BoxedLayer = if json_stdout {
        let fmt_layer = fmt::layer()
            .with_writer(std::io::stderr)
            .with_target(true)
            .with_level(true)
            .with_filter(fmt_filter);
        vec![
            chrome_layer.with_filter(chrome_filter).boxed(),
            fmt_layer.boxed(),
        ]
        .boxed()
    } else {
        let fmt_layer = fmt::layer()
            .with_target(true)
            .with_level(true)
            .with_filter(fmt_filter);
        vec![
            chrome_layer.with_filter(chrome_filter).boxed(),
            fmt_layer.boxed(),
        ]
        .boxed()
    };

    let (layers_reload, layers_handle) = reload::Layer::new(Some(combined));
    let (global_filter, filter_handle) = reload::Layer::new(LevelFilter::TRACE);
    let subscriber = tracing_subscriber::registry()
        .with(layers_reload)
        .with(global_filter);
    tracing::subscriber::set_global_default(subscriber)
        .context("install profiling tracing subscriber")?;
    // Bridge legacy `log::*` calls into the installed tracing subscriber.
    let _ = tracing_log::LogTracer::init();

    eprintln!(
        "Profiling enabled - trace will be written to {}",
        path.display()
    );
    Ok(Guard {
        global_filter: filter_handle,
        layers: layers_handle,
        _flush: flush,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    static CHECK_NATIVE_EXIT: AtomicBool = AtomicBool::new(false);

    struct LateLog;

    impl Drop for LateLog {
        fn drop(&mut self) {
            tracing::info!("thread-local info destructor");
            tracing::trace!("thread-local destructor");
        }
    }

    thread_local! {
        static LATE_LOG: LateLog = const { LateLog };
    }

    #[cfg(target_os = "linux")]
    #[used]
    #[unsafe(link_section = ".fini_array")]
    static NATIVE_EXIT: extern "C" fn() = late_native_log;

    #[cfg(target_os = "linux")]
    extern "C" fn late_native_log() {
        if CHECK_NATIVE_EXIT.load(Ordering::Relaxed) {
            tracing::info!("native info destructor");
            tracing::trace!("native destructor");
            tracing::info_span!("native info span").in_scope(|| {});
            tracing::trace_span!("native destructor span").in_scope(|| {});
        }
    }

    #[test]
    fn command_lifetime_process() {
        let Ok(directory) = std::env::var("RECO_PROFILING_TEST_DIRECTORY") else {
            return;
        };
        // This test runs alone in its own process, including native destructors.
        std::env::set_current_dir(directory).unwrap();
        // Initialize before the profiler so this destructor runs after its TLS.
        LATE_LOG.with(|_| {});
        let guard = super::init(false, &super::ProtectedPaths::default()).unwrap();
        tracing::info!("main event");
        log::info!("bridged log diagnostic");
        tracing::debug!(
            target: "reco::gpu_timing",
            gpu_stitch_ms = 0.75_f64,
            "gpu_stitch_pass"
        );
        std::thread::spawn(|| {
            tracing::info_span!("worker span").in_scope(|| tracing::info!("worker event"));
        })
        .join()
        .unwrap();
        let late_span = tracing::info_span!("retained span");
        if std::env::var_os("RECO_PROFILING_TEST_UNWIND").is_some() {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _guard = guard;
                    panic!("command failed");
                }))
                .is_err()
            );
        } else {
            drop(guard);
        }
        late_span.in_scope(|| tracing::info!("after shutdown"));
        drop(late_span);
        std::thread::spawn(|| tracing::info!("late worker"))
            .join()
            .unwrap();
        CHECK_NATIVE_EXIT.store(true, Ordering::Relaxed);
    }

    #[test]
    fn finishes_trace_before_late_logs_on_return_and_unwind() {
        for (unwind, custom_path, rust_log) in [
            (false, false, None),
            (true, false, None),
            (false, true, None),
            (false, false, Some("trace")),
        ] {
            let directory = std::env::temp_dir().join(format!(
                "reco-profiling-{}-{unwind}-{custom_path}-{}",
                std::process::id(),
                rust_log.unwrap_or("default")
            ));
            std::fs::create_dir(&directory).unwrap();
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args([
                "--exact",
                "profiling::tests::command_lifetime_process",
                "--nocapture",
            ]);
            child.env("RECO_PROFILING_TEST_DIRECTORY", &directory);
            child.env_remove("RECO_PROFILING_TEST_UNWIND");
            child.env_remove("RUST_LOG");
            if let Some(level) = rust_log {
                child.env("RUST_LOG", level);
            }
            child.env_remove(super::TRACE_PATH_ENV);
            let expected_path = if custom_path {
                let custom = directory.join("custom-trace.json");
                child.env(super::TRACE_PATH_ENV, &custom);
                custom
            } else {
                directory.join("reco-trace.json")
            };
            if unwind {
                child.env("RECO_PROFILING_TEST_UNWIND", "1");
            }
            let output = child.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                stdout.contains("bridged log diagnostic"),
                "fmt subscriber silenced log::info!: {stdout}"
            );
            if rust_log.is_none() {
                assert!(
                    !stdout.contains("gpu_stitch_pass"),
                    "GPU timing debug events should not spam default info stdout: {stdout}"
                );
            }
            if custom_path {
                assert!(
                    !directory.join("reco-trace.json").exists(),
                    "default reco-trace.json should not be created when RECO_TRACE_PATH is set"
                );
            }
            let trace = std::fs::read_to_string(&expected_path).unwrap();
            let _: serde_json::Value = serde_json::from_str(&trace).unwrap();
            for event in [
                "main event",
                "bridged log diagnostic",
                "gpu_stitch_pass",
                "gpu_stitch_ms",
                "worker event",
                "worker span",
            ] {
                assert!(trace.contains(event), "missing {event}");
            }
            for event in [
                "after shutdown",
                "late worker",
                "native destructor",
                "native info destructor",
                "thread-local destructor",
                "thread-local info destructor",
            ] {
                assert!(!trace.contains(event), "unexpected {event}");
            }
            std::fs::remove_file(&expected_path).unwrap();
            std::fs::remove_dir(directory).unwrap();
        }
    }

    fn protected_files(files: &[std::path::PathBuf]) -> super::ProtectedPaths {
        let mut protected = super::ProtectedPaths::default();
        for f in files {
            protected.push_literal(f);
        }
        protected
    }

    #[test]
    fn validate_trace_path_rejects_collisions_and_dangling_symlinks() {
        let dir =
            std::env::temp_dir().join(format!("reco-profiling-collision-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let cal = dir.join("match.json");
        std::fs::write(&cal, b"sentinel calibration").unwrap();
        let hard = dir.join("hard-match.json");
        std::fs::hard_link(&cal, &hard).unwrap();
        let out = dir.join("out.mp4");

        let cal_only = protected_files(std::slice::from_ref(&cal));
        let out_only = protected_files(std::slice::from_ref(&out));

        assert!(super::validate_trace_path(&cal, &cal_only).is_err());
        assert!(super::validate_trace_path(&hard, &cal_only).is_err());
        assert!(super::validate_trace_path(&dir.join("./match.json"), &cal_only).is_err());
        assert!(super::validate_trace_path(&out, &out_only).is_err());

        // Atomic temp sibling protection for `save_with_archive` targets.
        let mut atomic = super::ProtectedPaths::default();
        atomic.push_atomic_save_target(&cal);
        assert!(super::validate_trace_path(&dir.join(".match.json.4242.0.tmp"), &atomic).is_err());
        assert!(super::validate_trace_path(&dir.join("trace.json"), &atomic).is_ok());

        // Directory protection rejects the directory and any resolved path inside it.
        let snap_dir = dir.join("snapshots");
        let mut dir_protected = super::ProtectedPaths::default();
        dir_protected.push_directory(&snap_dir);
        assert!(super::validate_trace_path(&snap_dir, &dir_protected).is_err());
        assert!(super::validate_trace_path(&snap_dir.join("trace.json"), &dir_protected).is_err());
        assert!(
            super::validate_trace_path(&snap_dir.join("nested/trace.json"), &dir_protected)
                .is_err()
        );
        // Sibling directory sharing a string prefix must not false-positive.
        assert!(
            super::validate_trace_path(&dir.join("snapshots2/trace.json"), &dir_protected).is_ok()
        );

        #[cfg(unix)]
        {
            let sym = dir.join("sym-match.json");
            std::os::unix::fs::symlink(&cal, &sym).unwrap();
            assert!(super::validate_trace_path(&sym, &cal_only).is_err());

            let dangling = dir.join("dangling-trace.json");
            std::os::unix::fs::symlink(&out, &dangling).unwrap();
            assert!(
                super::validate_trace_path(&dangling, &super::ProtectedPaths::default()).is_err()
            );

            let dir_link = dir.join("alias-dir");
            std::os::unix::fs::symlink(&dir, &dir_link).unwrap();
            assert!(super::validate_trace_path(&dir_link.join("out.mp4"), &out_only).is_err());

            // Symlinked parent folded with `..` resolves through the symlink target before `..`.
            let real_dir = dir.join("real_dir");
            let real_sub = real_dir.join("sub");
            std::fs::create_dir_all(&real_sub).unwrap();
            let alias = dir.join("alias");
            std::os::unix::fs::symlink(&real_sub, &alias).unwrap();
            let real_out = real_dir.join("out.mp4");
            let alias_parent_out = alias.join("../out.mp4");
            let real_out_only = protected_files(std::slice::from_ref(&real_out));
            assert!(
                super::validate_trace_path(&alias_parent_out, &real_out_only).is_err(),
                "alias/../out.mp4 must collide with real_dir/out.mp4"
            );
            assert!(
                super::validate_trace_path(&alias_parent_out, &out_only).is_ok(),
                "alias/../out.mp4 resolves into real_dir, not dir"
            );

            // Symlink traversing into a protected directory is also rejected.
            std::fs::create_dir(&snap_dir).unwrap();
            let snap_alias = dir.join("snap-alias");
            std::os::unix::fs::symlink(&snap_dir, &snap_alias).unwrap();
            assert!(
                super::validate_trace_path(&snap_alias.join("trace.json"), &dir_protected).is_err()
            );
        }

        let distinct = dir.join("trace.json");
        assert!(
            super::validate_trace_path(&distinct, &protected_files(&[cal.clone(), out])).is_ok()
        );
        assert_eq!(std::fs::read(&cal).unwrap(), b"sentinel calibration");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn protected_paths_resolve_ffmpeg_urls_and_preserve_literal_file_prefix() {
        let mut protected = super::ProtectedPaths::default();
        protected.push_source_inputs(&[
            "file://localhost/tmp/a.mp4;FILE:/tmp/b.mp4;file:file:clip.mp4".to_string(),
            "http://unsupported.invalid/stream".to_string(),
            "rtsp://user:secret@10.0.0.1/live".to_string(),
        ]);
        for expected in [
            "/tmp/a.mp4",
            "//localhost/tmp/a.mp4",
            "/tmp/b.mp4",
            "file:file:clip.mp4",
            "file:clip.mp4",
            "clip.mp4",
        ] {
            assert!(
                protected
                    .files
                    .contains(&std::path::PathBuf::from(expected)),
                "missing expected protected input {expected}: {:?}",
                protected.files
            );
        }
        assert!(
            !protected
                .files
                .iter()
                .any(|p| p.to_string_lossy().contains("secret")),
            "RTSP credentials must never enter protected path list"
        );

        let mut ffmpeg = super::ProtectedPaths::default();
        ffmpeg.push_ffmpeg_path("file://localhost/tmp/out.mp4");
        ffmpeg.push_ffmpeg_path("FILE:/tmp/replay.mp4");
        ffmpeg.push_ffmpeg_path("file:///C:/videos/win.mp4");
        ffmpeg.push_ffmpeg_path("file:file:nested.mp4");
        ffmpeg.push_ffmpeg_path("file:clip.mp4 ");
        ffmpeg.push_ffmpeg_path("match_é.mp4");
        ffmpeg.push_ffmpeg_path("file:///capture/équipe.mp4");
        for expected in [
            "/tmp/out.mp4",
            "//localhost/tmp/out.mp4",
            "file://localhost/tmp/out.mp4",
            "/tmp/replay.mp4",
            "FILE:/tmp/replay.mp4",
            "C:/videos/win.mp4",
            "file:file:nested.mp4",
            "file:nested.mp4",
            "nested.mp4",
            "file:clip.mp4 ",
            "clip.mp4 ",
            "match_é.mp4",
            "/capture/équipe.mp4",
        ] {
            assert!(
                ffmpeg.files.contains(&std::path::PathBuf::from(expected)),
                "missing expected FFmpeg protected path {expected}: {:?}",
                ffmpeg.files
            );
        }

        let mut literal = super::ProtectedPaths::default();
        literal.push_literal("file:match.json");
        assert_eq!(
            literal.files,
            vec![std::path::PathBuf::from("file:match.json")]
        );

        let mut model = super::ProtectedPaths::default();
        model.push_model("models/yolo");
        model.push_model("foo.engine");
        assert!(
            model
                .directories
                .contains(&std::path::PathBuf::from("models/yolo"))
        );
        assert!(
            model
                .files
                .contains(&std::path::PathBuf::from("foo.labels"))
        );

        // Compound FFmpeg `concat:` / `concatf:` / `subfile:` inputs protect member paths.
        let mut compound = super::ProtectedPaths::default();
        compound.push_ffmpeg_path("concat:left1.ts|left2.ts");
        compound.push_ffmpeg_path("CONCAT:file:a.ts|file://localhost/tmp/b.ts");
        compound.push_ffmpeg_path("concatf:list.txt");
        compound.push_ffmpeg_path("subfile,,start,0,,:slice.mp4");
        for expected in [
            "concat:left1.ts|left2.ts",
            "left1.ts",
            "left2.ts",
            "a.ts",
            "/tmp/b.ts",
            "//localhost/tmp/b.ts",
            "list.txt",
            "slice.mp4",
        ] {
            assert!(
                compound.files.contains(&std::path::PathBuf::from(expected)),
                "missing compound FFmpeg member {expected}: {:?}",
                compound.files
            );
        }

        // Network URLs with `;` or `..` must be excluded before splitting or literal storage,
        // and any credential-bearing URI formatted in an error is redacted.
        let mut net_inputs = super::ProtectedPaths::default();
        net_inputs.push_source_inputs(&["rtsp://camera.invalid/live;crates".to_string()]);
        net_inputs.push_ffmpeg_path("rtsp://user:secret@camera.invalid/../../crates");
        assert!(
            net_inputs.files.is_empty(),
            "network URLs must not register local paths: {:?}",
            net_inputs.files
        );
        assert_eq!(
            super::format_path_redacted(std::path::Path::new(
                "rtsp://user:secret@camera.invalid/live"
            )),
            "rtsp://***@camera.invalid/live"
        );
        let cred_url = std::path::PathBuf::from("rtsp://user:secret@camera.invalid/live");
        let cred_prot = protected_files(std::slice::from_ref(&cred_url));
        let cred_err = super::validate_trace_path(&cred_url, &cred_prot)
            .unwrap_err()
            .to_string();
        assert!(!cred_err.contains("secret"), "leaked secret: {cred_err}");
        assert!(cred_err.contains("rtsp://***@camera.invalid/live"));
    }

    #[test]
    fn open_trace_file_checks_identity_before_truncating_and_cleans_up_new_collisions() {
        let dir =
            std::env::temp_dir().join(format!("reco-profiling-open-verify-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();

        // Existing non-colliding trace file is truncated cleanly.
        let trace = dir.join("trace.json");
        std::fs::write(&trace, b"stale trace contents").unwrap();
        let protected = super::ProtectedPaths::default();
        let file = super::open_trace_file(&trace, &protected).unwrap();
        drop(file);
        assert_eq!(std::fs::read(&trace).unwrap(), b"");

        // Post-open collision on an existing file (`created_new = false`) rejects without
        // truncating or deleting the protected sentinel.
        let sentinel = dir.join("Game.mp4");
        std::fs::write(&sentinel, b"sentinel media bytes").unwrap();
        let mut prot_existing = super::ProtectedPaths::default();
        prot_existing.push_literal(&sentinel);
        let opened_existing = std::fs::OpenOptions::new()
            .write(true)
            .truncate(false)
            .open(&sentinel)
            .unwrap();
        assert!(
            super::verify_opened_trace_file(opened_existing, false, &sentinel, &prot_existing)
                .is_err()
        );
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"sentinel media bytes");

        // Post-open handle-identity check rejects a handle aliasing `sentinel` even when the
        // supplied pathname resolves to an unrelated, non-colliding file.
        let alias = dir.join("alias.mp4");
        std::fs::hard_link(&sentinel, &alias).unwrap();
        let unrelated = dir.join("unrelated-trace.json");
        assert!(super::validate_trace_path(&unrelated, &prot_existing).is_ok());
        let opened_alias = std::fs::OpenOptions::new()
            .write(true)
            .truncate(false)
            .open(&alias)
            .unwrap();
        assert!(
            super::verify_opened_trace_file(opened_alias, false, &unrelated, &prot_existing)
                .is_err(),
            "opened handle aliasing protected sentinel must be rejected independently of path"
        );
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"sentinel media bytes");

        // Post-open collision on a newly created file (`created_new = true`) unlinks it.
        let newly_created = dir.join("new-collision.json");
        let opened_new = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&newly_created)
            .unwrap();
        let mut prot_new = super::ProtectedPaths::default();
        prot_new.push_literal(&newly_created);
        assert!(
            super::verify_opened_trace_file(opened_new, true, &newly_created, &prot_new).is_err()
        );
        assert!(
            !newly_created.exists(),
            "newly created colliding trace file must be removed"
        );

        // Case-folding helper matches mixed-case paths and subdirectories.
        assert_eq!(
            super::fold_path_components(std::path::Path::new("/tmp/Game.mp4")),
            super::fold_path_components(std::path::Path::new("/TMP/game.mp4"))
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn retargeted_parent_symlink_never_deletes_protected_file() {
        let dir = std::env::temp_dir().join(format!(
            "reco-profiling-retarget-symlink-{}",
            std::process::id()
        ));
        let dir_a = dir.join("dir_a");
        let dir_b = dir.join("dir_b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        let protected_b = dir_b.join("match.json");
        std::fs::write(&protected_b, b"protected dir_b").unwrap();

        let current = dir.join("current");
        std::os::unix::fs::symlink(&dir_a, &current).unwrap();
        let trace_path = current.join("match.json");

        let mut protected = super::ProtectedPaths::default();
        protected.push_literal(&protected_b);

        // Retarget `current` from `dir_a` to `dir_b` right after `create_new` creates
        // `dir_a/match.json`: post-open verification detects the collision with `dir_b/match.json`,
        // sees `(dev, ino)` no longer matches our created handle, and must NOT unlink `dir_b/match.json`.
        let err = super::open_trace_file_with_hook(&trace_path, &protected, || {
            let replacement = dir.join("current.next");
            std::os::unix::fs::symlink(&dir_b, &replacement).unwrap();
            std::fs::rename(&replacement, &current).unwrap();
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("must be distinct"),
            "expected collision error, got: {err}"
        );
        assert_eq!(
            std::fs::read(&protected_b).unwrap(),
            b"protected dir_b",
            "retargeted protected file must never be deleted"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn validate_and_open_do_not_block_on_unix_fifo() {
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!("reco-profiling-fifo-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let fifo = dir.join("camera.fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("spawn mkfifo");
        assert!(status.success(), "mkfifo failed: {status}");

        let trace = dir.join("trace.json");
        let fifo_clone = fifo.clone();
        let trace_clone = trace.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let mut protected = super::ProtectedPaths::default();
            protected.push_literal(&fifo_clone);
            // Colliding directly with the FIFO must fail promptly without opening it.
            assert!(super::validate_trace_path(&fifo_clone, &protected).is_err());
            // Opening a distinct trace file while a FIFO is protected must succeed promptly.
            let file = super::open_trace_file(&trace_clone, &protected).unwrap();
            drop(file);
            let _ = tx.send(());
        });

        rx.recv_timeout(Duration::from_secs(2))
            .expect("FIFO validation/open blocked instead of using non-blocking stat");
        handle.join().unwrap();
        assert!(trace.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
