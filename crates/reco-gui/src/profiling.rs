//! Opt-in Perfetto / Chrome trace layer for GUI profiling builds.
//!
//! Activated only when `RECO_TRACE_PATH` is set and non-empty so ordinary GUI
//! launches built with `--features profiling` do not drop trace files into CWD.
//! Uses non-destructive creation (`create_new`) so an accidental path collision
//! cannot truncate an existing calibration or media file before the UI loads it.

use std::path::PathBuf;
use std::sync::Mutex;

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

static ACTIVE_TRACE_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);

pub(crate) type TraceLayer =
    Filtered<reload::Layer<Option<ChromeLayer<Registry>>, Registry>, Targets, Registry>;

/// Return the currently open profiling trace path, if any, so GUI exports never overwrite it.
pub(crate) fn active_trace_path() -> Option<PathBuf> {
    ACTIVE_TRACE_PATH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Detaches the Chrome trace layer before its writer is flushed and joined on GUI exit.
#[must_use]
pub(crate) struct Guard {
    layer: reload::Handle<Option<ChromeLayer<Registry>>, Registry>,
    _flush: FlushGuard,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.layer.reload(None);
        *ACTIVE_TRACE_PATH.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Build an opt-in Chrome trace layer when `RECO_TRACE_PATH` is set.
pub(crate) fn maybe_layer() -> Option<(TraceLayer, Guard)> {
    let path = std::env::var_os(TRACE_PATH_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)?;
    // Non-destructive open: GUI inputs/outputs are chosen interactively after startup,
    // so refuse to overwrite any pre-existing file or symlink target.
    let writer = match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
    {
        Ok(file) => file,
        Err(error) => {
            eprintln!(
                "Warning: could not create GUI profiling trace {} (refusing to overwrite existing files): {error}",
                path.display()
            );
            return None;
        }
    };
    *ACTIVE_TRACE_PATH.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.clone());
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
        if mode == "unset" || mode == "existing" {
            assert_eq!(log::max_level(), log::LevelFilter::Info);
            assert!(guard._chrome.is_none());
            assert!(super::active_trace_path().is_none());
            return;
        }
        assert_eq!(log::max_level(), log::LevelFilter::Debug);
        assert!(guard._chrome.is_some());
        assert!(super::active_trace_path().is_some());
        reco_core::profile_scope!("preview_render_frame");
        log::info!("gui bridged log");
        tracing::debug!(
            target: "reco::gpu_timing",
            gpu_stitch_ms = 0.5_f64,
            "gpu_stitch_pass"
        );
        drop(guard);
        assert!(super::active_trace_path().is_none());
        tracing::info!("after gui trace drop");
    }

    #[test]
    fn gui_profiling_is_opt_in_and_non_destructive_via_reco_trace_path() {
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

        // Existing sentinel file at RECO_TRACE_PATH: refused non-destructively, bytes intact.
        let sentinel = directory.join("match.json");
        std::fs::write(&sentinel, b"preserve calibration sentinel").unwrap();
        let existing = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "profiling::tests::gui_profiling_trace_process",
                "--nocapture",
            ])
            .current_dir(&directory)
            .env("RECO_GUI_PROFILING_TEST_MODE", "existing")
            .env_remove("RUST_LOG")
            .env(super::TRACE_PATH_ENV, &sentinel)
            .output()
            .unwrap();
        assert!(existing.status.success(), "{existing:?}");
        assert_eq!(
            std::fs::read(&sentinel).unwrap(),
            b"preserve calibration sentinel",
            "existing file at RECO_TRACE_PATH must never be truncated"
        );

        // Fresh RECO_TRACE_PATH: writes valid JSON trace containing GUI spans & GPU timing.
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
        let _ = std::fs::remove_dir_all(&directory);
    }
}
