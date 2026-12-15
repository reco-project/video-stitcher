//! Own the process-wide profiler for the lifetime of a CLI command.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use tracing::level_filters::LevelFilter;
use tracing_chrome::FlushGuard;
use tracing_subscriber::{
    Layer, Registry, filter::Targets, fmt, layer::Layered, prelude::*, reload,
};

pub(super) use crate::path_guard::ProtectedPaths;
#[cfg(test)]
use crate::path_guard::fold_path_components;
use crate::path_guard::{
    format_path_redacted, opened_file_matches_path, validate_against_protected,
};

/// Environment variable overriding the Perfetto / Chrome trace output path.
pub(super) const TRACE_PATH_ENV: &str = "RECO_TRACE_PATH";
const DEFAULT_TRACE_PATH: &str = "reco-trace.json";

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

fn validate_trace_path(trace: &Path, protected: &ProtectedPaths) -> anyhow::Result<()> {
    validate_against_protected(trace, protected, "profiling trace path")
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
/// standard `fmt` layer (always on `stderr`) and `LogTracer` bridge.
pub(super) fn init(
    verbosity: crate::LogVerbosity,
    protected: &ProtectedPaths,
) -> anyhow::Result<Guard> {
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

    let fmt_filter = crate::build_env_filter(verbosity);
    let initial_max_level = <Targets as Layer<Registry>>::max_level_hint(&chrome_filter)
        .unwrap_or(LevelFilter::TRACE)
        .max(fmt_filter.max_level_hint().unwrap_or(LevelFilter::TRACE));

    let fmt_layer = fmt::layer()
        .with_writer(std::io::stderr)
        .with_target(true)
        .with_level(true)
        .with_filter(fmt_filter);
    let combined: BoxedLayer = vec![
        chrome_layer.with_filter(chrome_filter).boxed(),
        fmt_layer.boxed(),
    ]
    .boxed();

    let (layers_reload, layers_handle) = reload::Layer::new(Some(combined));
    let (global_filter, filter_handle) = reload::Layer::new(initial_max_level);
    let subscriber = tracing_subscriber::registry()
        .with(layers_reload)
        .with(global_filter);
    subscriber
        .try_init()
        .context("install profiling tracing subscriber")?;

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
        let guard = super::init(
            crate::LogVerbosity::Default,
            &super::ProtectedPaths::default(),
        )
        .unwrap();
        let expected_max = if std::env::var_os("RUST_LOG").is_some() {
            log::LevelFilter::Trace
        } else {
            log::LevelFilter::Debug
        };
        assert_eq!(log::max_level(), expected_max);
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
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("bridged log diagnostic"),
                "fmt subscriber should emit log::info! to stderr: {stderr}"
            );
            assert!(
                !stdout.contains("bridged log diagnostic"),
                "diagnostic logs must not pollute stdout: {stdout}"
            );
            if rust_log.is_none() {
                assert!(
                    !stderr.contains("gpu_stitch_pass"),
                    "GPU timing debug events should not spam default info stderr: {stderr}"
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
