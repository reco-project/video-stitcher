//! Own the process-wide profiler for the lifetime of a CLI command.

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
const MAX_SYMLINK_HOPS: usize = 16;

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

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(comp);
                }
            }
            other => normalized.push(other),
        }
    }
    normalized
}

fn resolve_for_collision(path: &Path) -> Option<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Some(canon);
    }
    let mut current = lexical_normalize(&std::path::absolute(path).ok()?);
    for _ in 0..MAX_SYMLINK_HOPS {
        if let Ok(canon) = std::fs::canonicalize(&current) {
            return Some(canon);
        }
        // If `current` itself is a dangling symlink, resolve its target relative to its parent.
        if current.is_symlink()
            && let Ok(target) = std::fs::read_link(&current)
        {
            let next = if target.is_absolute() {
                target
            } else {
                current.parent().map(|p| p.join(&target)).unwrap_or(target)
            };
            current = lexical_normalize(&next);
            continue;
        }
        break;
    }

    // Walk up until an existing ancestor can be canonicalized, then re-append the tail.
    let mut tail = Vec::new();
    let mut cursor = current.as_path();
    while !cursor.exists() {
        let name = cursor.file_name()?;
        tail.push(name.to_os_string());
        cursor = cursor.parent()?;
    }
    let mut resolved = std::fs::canonicalize(cursor).ok()?;
    for seg in tail.into_iter().rev() {
        resolved.push(seg);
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

fn validate_trace_path(trace: &Path, protected: &[PathBuf]) -> anyhow::Result<()> {
    if trace.is_symlink() && !trace.exists() {
        bail!(
            "profiling trace path {} is a dangling symlink",
            trace.display()
        );
    }
    for other in protected {
        if paths_collide(trace, other) {
            bail!(
                "profiling trace path {} must be distinct from command inputs and outputs ({})",
                trace.display(),
                other.display()
            );
        }
    }
    Ok(())
}

/// Start tracing after argument parsing, composing `ChromeLayer` alongside the
/// standard `fmt` layer and `LogTracer` bridge so `log::*` diagnostics remain visible.
pub(super) fn init(json_stdout: bool, protected: &[PathBuf]) -> anyhow::Result<Guard> {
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
        let guard = super::init(false, &[]).unwrap();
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

        assert!(super::validate_trace_path(&cal, std::slice::from_ref(&cal)).is_err());
        assert!(super::validate_trace_path(&hard, std::slice::from_ref(&cal)).is_err());
        assert!(
            super::validate_trace_path(&dir.join("./match.json"), std::slice::from_ref(&cal))
                .is_err()
        );
        assert!(super::validate_trace_path(&out, std::slice::from_ref(&out)).is_err());

        #[cfg(unix)]
        {
            let sym = dir.join("sym-match.json");
            std::os::unix::fs::symlink(&cal, &sym).unwrap();
            assert!(super::validate_trace_path(&sym, std::slice::from_ref(&cal)).is_err());

            let dangling = dir.join("dangling-trace.json");
            std::os::unix::fs::symlink(&out, &dangling).unwrap();
            assert!(super::validate_trace_path(&dangling, &[]).is_err());

            let dir_link = dir.join("alias-dir");
            std::os::unix::fs::symlink(&dir, &dir_link).unwrap();
            assert!(
                super::validate_trace_path(&dir_link.join("out.mp4"), std::slice::from_ref(&out))
                    .is_err()
            );
        }

        let distinct = dir.join("trace.json");
        assert!(super::validate_trace_path(&distinct, &[cal.clone(), out]).is_ok());
        assert_eq!(std::fs::read(&cal).unwrap(), b"sentinel calibration");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
