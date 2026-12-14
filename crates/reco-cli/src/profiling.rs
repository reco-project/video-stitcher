//! Own the process-wide profiler for the lifetime of a CLI command.

use std::path::PathBuf;

use anyhow::Context;
use tracing::level_filters::LevelFilter;
use tracing_chrome::{ChromeLayer, FlushGuard};
use tracing_subscriber::{EnvFilter, Registry, filter::Targets, fmt, prelude::*, reload};

/// Environment variable overriding the Perfetto / Chrome trace output path.
pub(super) const TRACE_PATH_ENV: &str = "RECO_TRACE_PATH";
const DEFAULT_TRACE_PATH: &str = "reco-trace.json";

/// Detaches the trace layer before its writer is flushed and joined.
#[must_use]
pub(super) struct Guard {
    layer: reload::Handle<Option<ChromeLayer<Registry>>, Registry>,
    _flush: FlushGuard,
}

impl Drop for Guard {
    fn drop(&mut self) {
        // Native destructors may log after Rust thread-local storage is gone.
        // They must not enter the profiler after the command has finished.
        let _ = self.layer.reload(None);
    }
}

/// Resolve the trace output path from `RECO_TRACE_PATH`, defaulting to `reco-trace.json`.
pub(super) fn trace_path() -> PathBuf {
    std::env::var_os(TRACE_PATH_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_TRACE_PATH))
}

/// Start tracing after argument parsing, composing `ChromeLayer` alongside the
/// standard `fmt` layer and `LogTracer` bridge so `log::*` diagnostics remain visible.
pub(super) fn init(json_stdout: bool) -> anyhow::Result<Guard> {
    let path = trace_path();
    let writer = std::fs::File::create(&path)
        .with_context(|| format!("create profiling trace {}", path.display()))?;
    let (chrome_layer, flush) = tracing_chrome::ChromeLayerBuilder::new()
        .writer(writer)
        .include_args(true)
        .build();
    let (chrome_reload, handle) = reload::Layer::new(Some(chrome_layer));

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

    if json_stdout {
        let fmt_layer = fmt::layer()
            .with_writer(std::io::stderr)
            .with_target(true)
            .with_level(true)
            .with_filter(fmt_filter);
        let subscriber = tracing_subscriber::registry()
            .with(chrome_reload.with_filter(chrome_filter))
            .with(fmt_layer);
        tracing::subscriber::set_global_default(subscriber)
            .context("install profiling tracing subscriber")?;
    } else {
        let fmt_layer = fmt::layer()
            .with_target(true)
            .with_level(true)
            .with_filter(fmt_filter);
        let subscriber = tracing_subscriber::registry()
            .with(chrome_reload.with_filter(chrome_filter))
            .with(fmt_layer);
        tracing::subscriber::set_global_default(subscriber)
            .context("install profiling tracing subscriber")?;
    }
    // Bridge legacy `log::*` calls into the installed tracing subscriber.
    let _ = tracing_log::LogTracer::init();

    eprintln!(
        "Profiling enabled - trace will be written to {}",
        path.display()
    );
    Ok(Guard {
        layer: handle,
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
            tracing::trace!("native destructor");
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
        let guard = super::init(false).unwrap();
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
        for (unwind, custom_path) in [(false, false), (true, false), (false, true)] {
            let directory = std::env::temp_dir().join(format!(
                "reco-profiling-{}-{unwind}-{custom_path}",
                std::process::id()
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
            assert!(
                !stdout.contains("gpu_stitch_pass"),
                "GPU timing debug events should not spam default info stdout: {stdout}"
            );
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
                "thread-local destructor",
            ] {
                assert!(!trace.contains(event), "unexpected {event}");
            }
            std::fs::remove_file(&expected_path).unwrap();
            std::fs::remove_dir(directory).unwrap();
        }
    }
}
