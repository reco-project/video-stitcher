//! Opt-in Perfetto / Chrome trace layer for GUI profiling builds.
//!
//! Activated only when `RECO_TRACE_PATH` is set and non-empty so ordinary GUI
//! launches built with `--features profiling` do not drop trace files into CWD.

use std::path::PathBuf;

use tracing::level_filters::LevelFilter;
use tracing_chrome::{ChromeLayer, FlushGuard};
use tracing_subscriber::{
    Registry,
    filter::{Filtered, Targets},
    prelude::*,
    reload,
};

/// Environment variable activating Chrome trace output for `reco-gui`.
pub(crate) const TRACE_PATH_ENV: &str = "RECO_TRACE_PATH";

pub(crate) type TraceLayer =
    Filtered<reload::Layer<Option<ChromeLayer<Registry>>, Registry>, Targets, Registry>;

/// Detaches the Chrome trace layer before its writer is flushed and joined on GUI exit.
#[must_use]
pub(crate) struct Guard {
    layer: reload::Handle<Option<ChromeLayer<Registry>>, Registry>,
    _flush: FlushGuard,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.layer.reload(None);
    }
}

/// Build an opt-in Chrome trace layer when `RECO_TRACE_PATH` is set.
pub(crate) fn maybe_layer() -> Option<(TraceLayer, Guard)> {
    let path = std::env::var_os(TRACE_PATH_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)?;
    let writer = match std::fs::File::create(&path) {
        Ok(file) => file,
        Err(error) => {
            eprintln!(
                "Warning: could not create GUI profiling trace {}: {error}",
                path.display()
            );
            return None;
        }
    };
    let (chrome_layer, flush) = tracing_chrome::ChromeLayerBuilder::new()
        .writer(writer)
        .include_args(true)
        .build();
    let (chrome_reload, handle) = reload::Layer::new(Some(chrome_layer));
    let filter = Targets::new()
        .with_default(LevelFilter::INFO)
        .with_target("reco::gpu_timing", LevelFilter::DEBUG);
    eprintln!(
        "GUI profiling enabled - trace will be written to {}",
        path.display()
    );
    Some((
        chrome_reload.with_filter(filter),
        Guard {
            layer: handle,
            _flush: flush,
        },
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn gui_profiling_trace_process() {
        let Ok(mode) = std::env::var("RECO_GUI_PROFILING_TEST_MODE") else {
            return;
        };
        let guard = crate::init_tracing();
        if mode == "unset" {
            assert!(guard._chrome.is_none());
            return;
        }
        assert!(guard._chrome.is_some());
        reco_core::profile_scope!("preview_render_frame");
        log::info!("gui bridged log");
        tracing::debug!(
            target: "reco::gpu_timing",
            gpu_stitch_ms = 0.5_f64,
            "gpu_stitch_pass"
        );
        drop(guard);
        tracing::info!("after gui trace drop");
    }

    #[test]
    fn gui_profiling_is_opt_in_via_reco_trace_path() {
        let directory =
            std::env::temp_dir().join(format!("reco-gui-profiling-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();

        // Unset RECO_TRACE_PATH: no trace file created.
        let unset = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "profiling::tests::gui_profiling_trace_process",
                "--nocapture",
            ])
            .current_dir(&directory)
            .env("RECO_GUI_PROFILING_TEST_MODE", "unset")
            .env_remove("RUST_LOG")
            .env_remove(super::TRACE_PATH_ENV)
            .output()
            .unwrap();
        assert!(unset.status.success(), "{unset:?}");
        assert!(!directory.join("reco-trace.json").exists());

        // Set RECO_TRACE_PATH: writes valid JSON trace containing GUI spans & GPU timing.
        let trace_path = directory.join("gui-trace.json");
        let enabled = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "profiling::tests::gui_profiling_trace_process",
                "--nocapture",
            ])
            .current_dir(&directory)
            .env("RECO_GUI_PROFILING_TEST_MODE", "set")
            .env_remove("RUST_LOG")
            .env(super::TRACE_PATH_ENV, &trace_path)
            .output()
            .unwrap();
        assert!(enabled.status.success(), "{enabled:?}");
        let trace = std::fs::read_to_string(&trace_path).unwrap();
        let _: serde_json::Value = serde_json::from_str(&trace).unwrap();
        for event in [
            "preview_render_frame",
            "gui bridged log",
            "gpu_stitch_pass",
            "gpu_stitch_ms",
        ] {
            assert!(trace.contains(event), "missing {event}");
        }
        assert!(!trace.contains("after gui trace drop"));
        let _ = std::fs::remove_file(&trace_path);
        let _ = std::fs::remove_dir(&directory);
    }
}
