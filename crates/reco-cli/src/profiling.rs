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
    /// Protect a literal filesystem path without stripping `file:` prefixes.
    pub(super) fn push_literal(&mut self, path: impl Into<PathBuf>) {
        self.files.push(path.into());
    }

    /// Protect an FFmpeg-opened file or URL (`file://localhost/...`, `file://...`,
    /// case-insensitive `FILE:` / `file:`), protecting both the resolved local path and the
    /// literal path when they differ.
    pub(super) fn push_ffmpeg_path(&mut self, raw: &str) {
        if let Some(resolved) = resolve_ffmpeg_file_url(raw) {
            self.files.push(resolved);
        }
        let literal = PathBuf::from(raw);
        if self.files.last() != Some(&literal) {
            self.files.push(literal);
        }
    }

    /// Protect `SourceSpec`-parsed inputs (`Stitch` and `Preview`), falling back to
    /// segment-by-segment FFmpeg URL resolution when the full input list is partially invalid.
    pub(super) fn push_source_inputs(&mut self, inputs: &[String]) {
        if let Ok(spec) = reco_io::SourceSpec::parse_inputs(inputs) {
            for path in spec.file_paths() {
                self.files.push(path.to_path_buf());
            }
            return;
        }
        for raw in inputs {
            for seg in raw.split(';') {
                let seg = seg.trim();
                if seg.is_empty() {
                    continue;
                }
                if let Ok(file_input) = seg.parse::<reco_io::FileInput>() {
                    self.files.extend(file_input.segments().iter().cloned());
                } else if let Some(resolved) = resolve_ffmpeg_file_url(seg) {
                    self.files.push(resolved);
                    let literal = PathBuf::from(seg);
                    if self.files.last() != Some(&literal) {
                        self.files.push(literal);
                    }
                } else if !has_uri_scheme(seg) {
                    self.files.push(PathBuf::from(seg));
                }
            }
        }
    }

    /// Protect a directory itself and every path resolving inside it.
    #[cfg(any(feature = "gstreamer", test))]
    pub(super) fn push_directory(&mut self, dir: impl Into<PathBuf>) {
        self.directories.push(dir.into());
    }

    /// Protect a target saved with `save_with_archive` and its sibling atomic temp files.
    pub(super) fn push_atomic_save_target(&mut self, target: impl Into<PathBuf>) {
        let target = target.into();
        self.files.push(target.clone());
        self.atomic_save_targets.push(target);
    }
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

fn has_uri_scheme(raw: &str) -> bool {
    let Some(idx) = raw.find("://") else {
        return false;
    };
    if idx < 2 {
        return false;
    }
    let bytes = &raw.as_bytes()[..idx];
    bytes[0].is_ascii_alphabetic()
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn resolve_ffmpeg_file_url(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("file://") {
        let rest = &trimmed[7..];
        if rest.is_empty()
            || rest.eq_ignore_ascii_case("localhost")
            || rest.eq_ignore_ascii_case("localhost/")
        {
            return None;
        }
        let local = if rest.len() > "localhost/".len()
            && rest[.."localhost/".len()].eq_ignore_ascii_case("localhost/")
        {
            format!("/{}", &rest["localhost/".len()..])
        } else if rest.starts_with('/') {
            rest.to_string()
        } else {
            // FFmpeg's `file:` protocol strips `file:` verbatim when no authority applies.
            return Some(PathBuf::from(&trimmed[5..]));
        };
        let local = strip_windows_file_url_slash(&local);
        if local.is_empty() || local == "/" {
            return None;
        }
        return Some(PathBuf::from(local));
    }
    if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("file:") {
        let rest = &trimmed[5..];
        if !rest.is_empty() {
            return Some(PathBuf::from(rest));
        }
    }
    None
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

fn paths_collide(first: &Path, second: &Path) -> bool {
    if first == second || same_file::is_same_file(first, second).unwrap_or(false) {
        return true;
    }
    resolve_for_collision(first)
        .zip(resolve_for_collision(second))
        .is_some_and(|(a, b)| a == b)
}

fn path_is_inside_dir(path: &Path, dir: &Path) -> bool {
    if paths_collide(path, dir) {
        return true;
    }
    resolve_for_collision(path)
        .zip(resolve_for_collision(dir))
        .is_some_and(|(resolved_path, resolved_dir)| resolved_path.starts_with(&resolved_dir))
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
    if resolved_trace.parent() != Some(resolved_target_parent.as_path()) {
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
    let Some(middle) = trace_name
        .strip_prefix(&prefix)
        .and_then(|s| s.strip_suffix(".tmp"))
    else {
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
            trace.display()
        );
    }
    for other in &protected.files {
        if paths_collide(trace, other) {
            bail!(
                "profiling trace path {} must be distinct from command inputs and outputs ({})",
                trace.display(),
                other.display()
            );
        }
    }
    for dir in &protected.directories {
        if path_is_inside_dir(trace, dir) {
            bail!(
                "profiling trace path {} must be distinct from command directory ({})",
                trace.display(),
                dir.display()
            );
        }
    }
    for target in &protected.atomic_save_targets {
        if collides_with_atomic_temp_sibling(trace, target) {
            bail!(
                "profiling trace path {} must be distinct from temporary output for {}",
                trace.display(),
                target.display()
            );
        }
    }
    Ok(())
}

/// Start tracing after argument parsing, composing `ChromeLayer` alongside the
/// standard `fmt` layer and `LogTracer` bridge so `log::*` diagnostics remain visible.
pub(super) fn init(json_stdout: bool, protected: &ProtectedPaths) -> anyhow::Result<Guard> {
    let path = trace_path();
    validate_trace_path(&path, protected)?;
    let writer = std::fs::File::create(&path)
        .with_context(|| format!("create profiling trace {}", path.display()))?;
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
            "file://localhost/tmp/a.mp4;FILE:/tmp/b.mp4".to_string(),
            "http://unsupported.invalid/stream".to_string(),
        ]);
        assert!(
            protected
                .files
                .contains(&std::path::PathBuf::from("/tmp/a.mp4"))
        );
        assert!(
            protected
                .files
                .contains(&std::path::PathBuf::from("/tmp/b.mp4"))
        );

        let mut ffmpeg = super::ProtectedPaths::default();
        ffmpeg.push_ffmpeg_path("file://localhost/tmp/out.mp4");
        ffmpeg.push_ffmpeg_path("FILE:/tmp/replay.mp4");
        ffmpeg.push_ffmpeg_path("file:///C:/videos/win.mp4");
        assert!(
            ffmpeg
                .files
                .contains(&std::path::PathBuf::from("/tmp/out.mp4"))
        );
        assert!(
            ffmpeg
                .files
                .contains(&std::path::PathBuf::from("file://localhost/tmp/out.mp4"))
        );
        assert!(
            ffmpeg
                .files
                .contains(&std::path::PathBuf::from("/tmp/replay.mp4"))
        );
        assert!(
            ffmpeg
                .files
                .contains(&std::path::PathBuf::from("FILE:/tmp/replay.mp4"))
        );
        assert!(
            ffmpeg
                .files
                .contains(&std::path::PathBuf::from("C:/videos/win.mp4"))
        );

        let mut literal = super::ProtectedPaths::default();
        literal.push_literal("file:match.json");
        assert_eq!(
            literal.files,
            vec![std::path::PathBuf::from("file:match.json")]
        );
    }
}
