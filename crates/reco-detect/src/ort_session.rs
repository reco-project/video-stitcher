//! Shared ORT session builder, execution-provider probing, and caching.

use std::path::Path;

use ort::session::Session;
use ort::session::builder::SessionBuilder;

use crate::detectors::cpu::parse_onnx_names;
use crate::probe::AiProbeResult;

#[cfg(feature = "tensorrt")]
mod cache;
mod session;

pub use session::{DevicePreference, OrtSession, OrtSessionOptions};

/// Errors from ORT session creation.
///
/// `RuntimeUnavailable` deliberately carries a plain `String`: with
/// load-dynamic and no loadable runtime, constructing any `ort::Error`
/// calls `CreateStatus` through `api()` and self-deadlocks in ort's init
/// (#446), so no `ort::Error` may exist for this case.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    /// Unsupported model input or output contract.
    #[error("{0}")]
    UnsupportedModel(String),
    #[error("{0}")]
    RuntimeUnavailable(String),
    #[error(transparent)]
    Ort(#[from] ort::Error),
    /// Reading the ONNX file for the TensorRT engine cache key failed.
    #[cfg(feature = "tensorrt")]
    #[error("Cannot read model {}: {source}", path.display())]
    ModelRead {
        /// Selected model file.
        path: std::path::PathBuf,
        /// Underlying filesystem failure.
        source: std::io::Error,
    },
}

/// One-shot verdict and shared process-global [`ort::environment::Environment`].
///
/// With load-dynamic, ort's first API call dlopens the runtime; probing the
/// dylib with our own dlopen first avoids ort's failing init path (#446)
/// and lets us report missing or incompatible runtimes without entering ort.
/// Once initialized, the single process-wide `Environment` stays alive for
/// all subsequent `Session::builder` calls.
static ORT_RUNTIME: std::sync::OnceLock<Result<ort::environment::Environment, String>> =
    std::sync::OnceLock::new();

/// Return the process-global ORT environment, initializing it once.
fn ort_environment() -> Result<&'static ort::environment::Environment, String> {
    match ORT_RUNTIME.get_or_init(|| {
        probe_ort_dylib()?;
        // The probe proved the dylib loads and is API-compatible, so
        // ort's init cannot reach the failing load path.
        // catch_unwind stays as a backstop for exotic init panics.
        match std::panic::catch_unwind(|| {
            let env = ort::init().build()?;
            Session::builder(&env)?;
            Ok::<_, ort::Error>(env)
        }) {
            Ok(Ok(env)) => Ok(env),
            Ok(Err(e)) => Err(format!("ONNX Runtime init failed: {e}")),
            Err(_) => Err("ONNX Runtime initialization panicked".to_string()),
        }
    }) {
        Ok(env) => Ok(env),
        Err(reason) => Err(reason.clone()),
    }
}

/// `Ok` when the ONNX Runtime library loaded; `Err` with the reason otherwise.
#[cfg(test)]
pub(crate) fn ort_runtime_available() -> Result<(), String> {
    ort_environment().map(|_| ())
}

/// Verify the ONNX Runtime dynamic library loads and is API-compatible
/// without going through ort (see [`ort_runtime_available`]). Mirrors
/// ort's resolution order: `ORT_DYLIB_PATH`, else the platform soname
/// next to the executable, else the plain soname via the system search
/// path.
#[cfg(feature = "load-dynamic")]
fn probe_ort_dylib() -> Result<(), String> {
    use std::ffi::{CStr, c_char, c_void};

    #[cfg(target_os = "windows")]
    const SONAME: &str = "onnxruntime.dll";
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const SONAME: &str = "libonnxruntime.so";
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const SONAME: &str = "libonnxruntime.dylib";

    // Field order mirrors OrtApiBase in onnxruntime_c_api.h.
    #[repr(C)]
    struct OrtApiBase {
        get_api: unsafe extern "system" fn(u32) -> *const c_void,
        get_version_string: unsafe extern "system" fn() -> *const c_char,
    }

    let name = match std::env::var("ORT_DYLIB_PATH") {
        Ok(s) if !s.is_empty() => std::path::PathBuf::from(s),
        _ => std::path::PathBuf::from(SONAME),
    };
    let path = if name.is_absolute() {
        name
    } else {
        match std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|d| d.join(&name)))
        {
            Some(p) if p.exists() => p,
            _ => name,
        }
    };

    let lib = unsafe { libloading::Library::new(&path) }.map_err(|e| {
        format!(
            "ONNX Runtime library not found (`{}`: {e}). Install onnxruntime or \
             place the library next to the executable.",
            path.display()
        )
    })?;
    let version = unsafe {
        let base_getter: libloading::Symbol<unsafe extern "system" fn() -> *const OrtApiBase> = lib
            .get(b"OrtGetApiBase")
            .map_err(|e| format!("`{}` is not an ONNX Runtime library: {e}", path.display()))?;
        let base = base_getter();
        if base.is_null() {
            return Err(format!("`{}`: OrtGetApiBase returned null", path.display()));
        }
        CStr::from_ptr(((*base).get_version_string)())
            .to_string_lossy()
            .into_owned()
    };
    let minor = version
        .split('.')
        .nth(1)
        .and_then(|m| m.parse::<u32>().ok())
        .unwrap_or(0);
    if minor < ort::MINOR_VERSION {
        return Err(format!(
            "ONNX Runtime at `{}` is version {version}; ort needs >= 1.{}",
            path.display(),
            ort::MINOR_VERSION
        ));
    }
    // Keep the mapping alive: ort dlopens the same file next (refcounted),
    // and the probe's compatibility verdict must keep holding.
    std::mem::forget(lib);
    log::info!("ONNX Runtime {version} found at {}", path.display());
    Ok(())
}

/// Statically linked ort cannot fail to load.
#[cfg(not(feature = "load-dynamic"))]
fn probe_ort_dylib() -> Result<(), String> {
    Ok(())
}

/// Return a persistent cache directory for model engine/compilation caches.
///
/// Resolves to `{platform_cache_dir}/reco/{subdir}`:
/// - Linux: `~/.cache/reco/{subdir}`
/// - macOS: `~/Library/Caches/reco/{subdir}`
/// - Windows: `{FOLDERID_LocalAppData}/reco/{subdir}`
///
/// Falls back to `{temp_dir}/reco/{subdir}` if the platform cache directory
/// is unavailable. Creates the directory (with 0o700 permissions on Unix)
/// if it does not already exist.
#[cfg(feature = "tensorrt")]
fn reco_cache_dir(subdir: &str) -> std::path::PathBuf {
    let base = dirs::cache_dir().unwrap_or_else(std::env::temp_dir);
    let dir = base.join("reco").join(subdir);

    // create_dir_all is a no-op if the directory already exists, avoiding
    // the TOCTOU race of checking exists() then creating.
    if let Err(e) = std::fs::create_dir_all(&dir) {
        log::warn!("Failed to create cache dir {}: {e}", dir.display());
        // Return it anyway - ORT will get a clear error if it can't write.
        return dir;
    }

    // Restrict permissions on Unix (user-only). Safe to call on an
    // existing directory - it just updates the mode.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o700);
        if let Err(e) = std::fs::set_permissions(&dir, perms) {
            log::warn!("Failed to set cache dir permissions: {e}");
        }
    }

    dir
}

/// Per-provider graph node count assigned by ONNX Runtime after model load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProviderNodeCount {
    /// Normalized provider name (e.g. `"TensorRT"`, `"CUDA"`, `"CoreML"`, `"DirectML"`, `"CPU"`).
    pub(crate) provider: String,
    /// Number of graph nodes assigned to this provider.
    pub(crate) nodes: usize,
}

/// Classification of how ONNX Runtime placed model graph nodes relative to requested GPU EPs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlacementKind {
    /// All assigned nodes placed on one or more accelerated (non-CPU) execution providers.
    AcceleratedOnly,
    /// Nodes split across accelerated EP(s) and `CPU` (partial CPU fallback).
    MixedWithCpuFallback,
    /// All assigned nodes placed on `CPU` despite registered or failed GPU EP(s).
    FullCpuFallback,
    /// Pure CPU placement with no requested or failed GPU EP.
    CpuOnly,
    /// Post-load graph assignment info was unavailable; summary reflects registered providers only.
    RegisteredOnly,
}

/// Structured post-load ORT execution provider placement summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EpPlacementSummary {
    /// All post-load assigned providers with non-zero node counts (including `"CPU"` in mixed graphs).
    pub(crate) assigned: Vec<ProviderNodeCount>,
    /// Placement classification (pure GPU, mixed GPU+CPU partial fallback, full CPU fallback, CPU-only, or registered-only).
    pub(crate) kind: PlacementKind,
    /// Human-readable label exposed via `Detector::execution_provider()` and telemetry.
    pub(crate) label: String,
}

/// Created ORT session along with validated input metadata and execution provider placement summary.
pub(crate) struct CreatedOrtSession {
    pub(crate) session: Session,
    pub(crate) input_size: u32,
    pub(crate) labels: Vec<String>,
    pub(crate) placement: EpPlacementSummary,
}

fn normalize_ort_ep_name(raw: &str) -> String {
    match raw {
        "TensorrtExecutionProvider" | "NvTensorRTRTXExecutionProvider" | "TensorRT" => {
            "TensorRT".to_string()
        }
        "CUDAExecutionProvider" | "CUDA" => "CUDA".to_string(),
        "CoreMLExecutionProvider" | "CoreML" => "CoreML".to_string(),
        "DmlExecutionProvider" | "DirectML" => "DirectML".to_string(),
        "CPUExecutionProvider" | "CPU" => "CPU".to_string(),
        other => other
            .strip_suffix("ExecutionProvider")
            .filter(|trimmed| !trimmed.is_empty())
            .unwrap_or(other)
            .to_string(),
    }
}

/// Query per-EP graph node counts assigned by ONNX Runtime after model load.
///
/// Requires `session.record_ep_graph_assignment_info = "1"` on the session builder.
fn assigned_execution_providers(session: &Session) -> Result<Vec<(String, usize)>, ort::Error> {
    use ort::AsPointer;
    use std::ffi::CStr;

    let api = ort::api();
    let mut subgraphs_ptr: *const *const ort::sys::OrtEpAssignedSubgraph = std::ptr::null();
    let mut num_subgraphs: usize = 0;
    // SAFETY: `session.ptr()` is a valid live `OrtSession` handle and the output pointers are
    // valid stack locals. Returned array and subgraph handles are owned by `session` and must
    // not be freed.
    let status = unsafe {
        (api.Session_GetEpGraphAssignmentInfo)(
            session.ptr(),
            &mut subgraphs_ptr,
            &mut num_subgraphs,
        )
    };
    // SAFETY: `status` was returned by `Session_GetEpGraphAssignmentInfo`.
    unsafe { ort::Error::result_from_status(status)? };
    if num_subgraphs == 0 || subgraphs_ptr.is_null() {
        return Ok(Vec::new());
    }
    // SAFETY: `Session_GetEpGraphAssignmentInfo` succeeded and returned `num_subgraphs` pointers
    // valid for the lifetime of `session`.
    let subgraphs = unsafe { std::slice::from_raw_parts(subgraphs_ptr, num_subgraphs) };
    let mut counts: Vec<(String, usize)> = Vec::new();
    for &sg in subgraphs {
        if sg.is_null() {
            continue;
        }
        let mut ep_name_ptr: *const std::ffi::c_char = std::ptr::null();
        // SAFETY: `sg` is a valid non-null `OrtEpAssignedSubgraph` owned by `session`.
        let status = unsafe { (api.EpAssignedSubgraph_GetEpName)(sg, &mut ep_name_ptr) };
        // SAFETY: `status` was returned by `EpAssignedSubgraph_GetEpName`.
        unsafe { ort::Error::result_from_status(status)? };
        if ep_name_ptr.is_null() {
            continue;
        }
        // SAFETY: `ep_name_ptr` is a NUL-terminated UTF-8 string owned by `sg` (do not free).
        let ep_name = unsafe { CStr::from_ptr(ep_name_ptr) }
            .to_string_lossy()
            .into_owned();
        let mut nodes_ptr: *const *const ort::sys::OrtEpAssignedNode = std::ptr::null();
        let mut num_nodes: usize = 0;
        // SAFETY: `sg` is a valid non-null `OrtEpAssignedSubgraph` owned by `session`.
        let status =
            unsafe { (api.EpAssignedSubgraph_GetNodes)(sg, &mut nodes_ptr, &mut num_nodes) };
        // SAFETY: `status` was returned by `EpAssignedSubgraph_GetNodes`.
        unsafe { ort::Error::result_from_status(status)? };
        let normalized = normalize_ort_ep_name(&ep_name);
        if let Some((_, existing)) = counts.iter_mut().find(|(n, _)| n == &normalized) {
            *existing += num_nodes;
        } else {
            counts.push((normalized, num_nodes));
        }
    }
    Ok(counts)
}

fn canonical_ep_sort_key(provider: &str) -> (u8, &str) {
    let rank = match provider {
        "TensorRT" => 0,
        "CUDA" => 1,
        "CoreML" => 2,
        "DirectML" => 3,
        "CPU" => u8::MAX,
        _ => 4,
    };
    (rank, provider)
}

/// Summarize effective ORT execution provider placement from post-load graph assignment info,
/// preserving all assigned providers and node counts (including `CPU` nodes in mixed GPU+CPU
/// graphs) and falling back to explicitly labeled registered providers when assignment info is
/// unavailable.
pub(crate) fn summarize_ep_placement(
    assigned: Option<&[(String, usize)]>,
    report: &AiProbeResult,
) -> EpPlacementSummary {
    let mut registered_accel: Vec<&str> = report
        .providers
        .iter()
        .map(String::as_str)
        .filter(|p| *p != "CPU")
        .collect();
    registered_accel.sort_by_key(|p| canonical_ep_sort_key(p));
    registered_accel.dedup();
    if let Some(eps) = assigned {
        let mut accel: Vec<ProviderNodeCount> = Vec::new();
        let mut cpu_nodes = 0usize;
        for (raw_ep, nodes) in eps {
            if *nodes == 0 {
                continue;
            }
            let normalized = normalize_ort_ep_name(raw_ep);
            if normalized == "CPU" {
                cpu_nodes += *nodes;
            } else if let Some(existing) = accel.iter_mut().find(|p| p.provider == normalized) {
                existing.nodes += *nodes;
            } else {
                accel.push(ProviderNodeCount {
                    provider: normalized,
                    nodes: *nodes,
                });
            }
        }
        accel.sort_by(|a, b| {
            canonical_ep_sort_key(&a.provider).cmp(&canonical_ep_sort_key(&b.provider))
        });
        let mut all_assigned = accel;
        let has_accel = !all_assigned.is_empty();
        if cpu_nodes > 0 {
            all_assigned.push(ProviderNodeCount {
                provider: "CPU".to_string(),
                nodes: cpu_nodes,
            });
        }
        if !all_assigned.is_empty() {
            let (kind, label) = match (has_accel, cpu_nodes > 0) {
                (true, false) => (
                    PlacementKind::AcceleratedOnly,
                    all_assigned
                        .iter()
                        .map(|p| p.provider.as_str())
                        .collect::<Vec<_>>()
                        .join(" + "),
                ),
                (true, true) => {
                    let breakdown = all_assigned
                        .iter()
                        .map(|p| format!("{}={}", p.provider, p.nodes))
                        .collect::<Vec<_>>()
                        .join(" + ");
                    (
                        PlacementKind::MixedWithCpuFallback,
                        format!("{breakdown} (partial CPU fallback)"),
                    )
                }
                (false, true) => {
                    if !registered_accel.is_empty() || !report.errors.is_empty() {
                        (PlacementKind::FullCpuFallback, "CPU (fallback)".to_string())
                    } else {
                        (PlacementKind::CpuOnly, "CPU".to_string())
                    }
                }
                (false, false) => unreachable!("checked !all_assigned.is_empty()"),
            };
            return EpPlacementSummary {
                assigned: all_assigned,
                kind,
                label,
            };
        }
    }
    let (kind, label) = if !registered_accel.is_empty() {
        (
            PlacementKind::RegisteredOnly,
            format!("{} (registered)", registered_accel.join(" + ")),
        )
    } else if !report.errors.is_empty() {
        (PlacementKind::FullCpuFallback, "CPU (fallback)".to_string())
    } else {
        (PlacementKind::CpuOnly, "CPU".to_string())
    };
    EpPlacementSummary {
        assigned: Vec::new(),
        kind,
        label,
    }
}

/// Create an ORT session for host-memory input with platform-specific providers and CPU fallback.
///
/// CUDA-memory detectors use a separate checked entry point into the same builder.
pub(crate) fn create_ort_session(
    model_path: &Path,
    fallback_labels: Vec<String>,
) -> Result<CreatedOrtSession, SessionError> {
    create_session(model_path, fallback_labels, false)
}

#[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn create_cuda_ort_session(
    model_path: &Path,
    fallback_labels: Vec<String>,
) -> Result<CreatedOrtSession, SessionError> {
    create_session(model_path, fallback_labels, true)
}

/// Register providers with explicit failures, before any model or device input is used.
pub(crate) fn session_builder(
    cuda_input: bool,
    model_path: Option<&Path>,
) -> Result<(SessionBuilder, AiProbeResult), SessionError> {
    session_builder_with_options(cuda_input, model_path, &OrtSessionOptions::default())
}

pub(crate) fn session_builder_with_options(
    cuda_input: bool,
    model_path: Option<&Path>,
    options: &OrtSessionOptions,
) -> Result<(SessionBuilder, AiProbeResult), SessionError> {
    // Session::builder() must not run when the runtime cannot load: ort's
    // failing init self-deadlocks/panics without our preflight gate (#446),
    // so ort_environment() is the only safe way to initialize and retrieve
    // the shared Environment.
    let env = ort_environment().map_err(SessionError::RuntimeUnavailable)?;
    let mut builder = Session::builder(env)?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(ort::Error::from)?;

    let mut report = AiProbeResult {
        providers: Vec::new(),
        errors: Vec::new(),
    };

    if options.preferred_device != DevicePreference::Cpu {
        // Optional runtime-loaded plugin EPs (e.g. NvTensorRTRTX, OpenVINO, MIGraphX, WebGPU).
        // ORT rejects duplicate library registration per process, so track registered names
        // globally and always proceed to device attachment on subsequent sessions.
        static REGISTERED_EP_LIBS: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashSet<String>>,
        > = std::sync::OnceLock::new();
        for (name, lib_path) in &options.plugin_eps {
            let mut reg_guard = REGISTERED_EP_LIBS
                .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let ready = if reg_guard.contains(name) {
                true
            } else {
                match env.register_ep_library(name, lib_path) {
                    Ok(()) => {
                        reg_guard.insert(name.clone());
                        true
                    }
                    Err(err) => {
                        log::warn!(
                            "ORT: plugin EP library '{name}' ({}) registration failed: {err}",
                            lib_path.display()
                        );
                        report.errors.push(format!("{name}: {err}"));
                        false
                    }
                }
            };
            drop(reg_guard);
            if ready {
                let matching: Vec<_> = env
                    .devices()
                    .filter(|dev| {
                        dev.ep()
                            .ok()
                            .is_some_and(|ep| ep.eq_ignore_ascii_case(name) || ep.contains(name))
                    })
                    .take(1)
                    .collect();
                if let Some(dev) = matching.into_iter().next() {
                    builder = match builder.with_devices([dev], None) {
                        Ok(b) => {
                            log::info!("ORT: plugin EP '{name}' attached");
                            report.providers.push(name.clone());
                            b
                        }
                        Err(err) => {
                            log::warn!("ORT: plugin EP '{name}' attach failed: {err}");
                            report.errors.push(format!("{name}: {err}"));
                            err.recover()
                        }
                    };
                }
            }
        }

        let mut dml_registered = false;
        for (name, supports_cuda, provider) in
            configured_providers(model_path, options.dxgi_adapter_index)?
        {
            if cuda_input && !supports_cuda {
                continue;
            }
            builder = match builder.with_execution_providers([provider.error_on_failure()]) {
                Ok(builder) => {
                    log::info!("ORT: {name} execution provider registered");
                    if name == "DirectML" {
                        dml_registered = true;
                    }
                    report.providers.push(name.into());
                    builder
                }
                Err(error) => {
                    log::warn!("ORT: {name} registration failed: {error}");
                    report.errors.push(format!("{name}: {error}"));
                    error.recover()
                }
            };
        }
        // Microsoft DirectML docs require disabling memory patterns and parallel execution.
        if dml_registered {
            builder = builder
                .with_memory_pattern(false)
                .map_err(ort::Error::from)?
                .with_parallel_execution(false)
                .map_err(ort::Error::from)?;
        }
    }
    if cuda_input && report.providers.is_empty() {
        return Err(SessionError::RuntimeUnavailable(format!(
            "CUDA input requires a registered TensorRT or CUDA execution provider. {}",
            report.errors.join("; ")
        )));
    }
    // ORT supplies CPU fallback for host inputs and unsupported graph partitions.
    report.providers.push("CPU".into());
    Ok((builder, report))
}

fn configured_providers(
    model_path: Option<&Path>,
    dxgi_adapter_index: Option<u32>,
) -> Result<Vec<(&'static str, bool, ort::ep::ExecutionProviderDispatch)>, SessionError> {
    use crate::catalog::{ALL_DETECTOR_BACKENDS, OrtExecutionProvider};

    #[cfg(not(feature = "tensorrt"))]
    let _ = model_path;
    #[cfg(not(all(
        target_os = "windows",
        not(any(feature = "tensorrt", feature = "cuda"))
    )))]
    let _ = dxgi_adapter_index;

    let mut providers = Vec::new();
    for spec in ALL_DETECTOR_BACKENDS.iter().filter(|s| s.is_compiled()) {
        let Some(ep) = spec.ort_ep else {
            continue;
        };
        let dispatch = match ep {
            OrtExecutionProvider::TensorRt => {
                #[cfg(feature = "tensorrt")]
                {
                    let cache = reco_cache_dir("trt-cache");
                    let path = cache.to_string_lossy();
                    let mut provider = ort::ep::TensorRT::default()
                        .with_fp16(true)
                        .with_engine_cache(model_path.is_some())
                        .with_engine_cache_path(&path)
                        .with_timing_cache(true)
                        .with_timing_cache_path(&path)
                        .with_builder_optimization_level(3);
                    if let Some(model) = model_path {
                        let prefix =
                            cache::engine_prefix(model, ort::info()).map_err(|source| {
                                SessionError::ModelRead {
                                    path: model.to_owned(),
                                    source,
                                }
                            })?;
                        provider = provider.with_engine_cache_prefix(prefix);
                    }
                    Some(provider.build())
                }
                #[cfg(not(feature = "tensorrt"))]
                {
                    None
                }
            }
            OrtExecutionProvider::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    Some(ort::ep::CUDA::default().build())
                }
                #[cfg(not(feature = "cuda"))]
                {
                    None
                }
            }
            OrtExecutionProvider::DirectMl => {
                // DirectML is mutually exclusive with TensorRT and CUDA in the same
                // ORT session (enforced in `DetectorBackendSpec::is_compiled()`).
                #[cfg(all(
                    target_os = "windows",
                    not(any(feature = "tensorrt", feature = "cuda"))
                ))]
                {
                    let dml = match dxgi_adapter_index.and_then(|idx| i32::try_from(idx).ok()) {
                        Some(device_id) => {
                            log::info!("ORT: DirectML targeting DXGI adapter index {device_id}");
                            ort::ep::DirectML::default().with_device_id(device_id)
                        }
                        None => ort::ep::DirectML::default().with_performance_preference(
                            ort::ep::directml::PerformancePreference::HighPerformance,
                        ),
                    };
                    Some(dml.build())
                }
                #[cfg(not(all(
                    target_os = "windows",
                    not(any(feature = "tensorrt", feature = "cuda"))
                )))]
                {
                    None
                }
            }
            // CPU fallback is implicitly registered by ORT.
            OrtExecutionProvider::Cpu => None,
        };
        if let Some(dispatch) = dispatch {
            providers.push((spec.name, spec.supports_cuda_input(), dispatch));
        }
    }
    Ok(providers)
}

fn build_raw_session(
    model_path: &Path,
    cuda_input: bool,
    options: &OrtSessionOptions,
) -> Result<(Session, EpPlacementSummary), SessionError> {
    let (mut builder, report) =
        session_builder_with_options(cuda_input, Some(model_path), options)?;
    builder = match builder.with_config_entry("session.record_ep_graph_assignment_info", "1") {
        Ok(b) => b,
        Err(err) => {
            log::debug!("ORT: could not enable EP graph assignment recording: {err}");
            err.recover()
        }
    };
    let session = {
        // ORT model loading registers custom-op domains in a global registry.
        // Serialize our loads to avoid registration races, never inference.
        static MODEL_LOAD: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _load = MODEL_LOAD.lock().unwrap_or_else(|e| e.into_inner());
        builder.commit_from_file(model_path)?
    };
    let assigned = match assigned_execution_providers(&session) {
        Ok(eps) if !eps.is_empty() => {
            let summary = eps
                .iter()
                .map(|(ep, nodes)| format!("{ep}={nodes} nodes"))
                .collect::<Vec<_>>()
                .join(", ");
            log::info!("ORT: graph assignment: {summary}");
            Some(eps)
        }
        Ok(_) => None,
        Err(err) => {
            log::debug!("ORT: could not query EP graph assignment info: {err}");
            None
        }
    };
    let placement = summarize_ep_placement(assigned.as_deref(), &report);
    match placement.kind {
        PlacementKind::FullCpuFallback => {
            let registered_gpu: Vec<&str> = report
                .providers
                .iter()
                .map(String::as_str)
                .filter(|p| *p != "CPU")
                .collect();
            if !registered_gpu.is_empty() {
                log::warn!(
                    "ORT: registered GPU execution provider(s) ({}) received 0 graph nodes; running inference on CPU",
                    registered_gpu.join(", ")
                );
            } else {
                log::warn!(
                    "ORT: all compiled GPU execution providers failed ({}); running inference on CPU",
                    report.errors.join("; ")
                );
            }
        }
        PlacementKind::MixedWithCpuFallback => {
            let breakdown = placement
                .assigned
                .iter()
                .map(|p| format!("{}={} nodes", p.provider, p.nodes))
                .collect::<Vec<_>>()
                .join(", ");
            let cpu_nodes: usize = placement
                .assigned
                .iter()
                .filter(|p| p.provider == "CPU")
                .map(|p| p.nodes)
                .sum();
            let total_nodes: usize = placement.assigned.iter().map(|p| p.nodes).sum();
            log::warn!(
                "ORT: partial CPU fallback ({cpu_nodes}/{total_nodes} graph nodes on CPU): {breakdown}"
            );
        }
        PlacementKind::AcceleratedOnly | PlacementKind::CpuOnly | PlacementKind::RegisteredOnly => {
        }
    }
    Ok((session, placement))
}

fn create_session(
    model_path: &Path,
    fallback_labels: Vec<String>,
    cuda_input: bool,
) -> Result<CreatedOrtSession, SessionError> {
    if let Some(msg) = crate::detectors::coreml_model_on_ort_error(model_path) {
        return Err(SessionError::UnsupportedModel(msg));
    }
    let (session, placement) =
        build_raw_session(model_path, cuda_input, &OrtSessionOptions::default())?;

    // Extract input size from model metadata (BCHW layout).
    if session.inputs().len() != 1 || session.outputs().len() != 1 {
        return Err(SessionError::UnsupportedModel(
            "expected one image input and one detection output".into(),
        ));
    }
    let input_size = match session.inputs()[0].dtype() {
        ort::value::ValueType::Tensor {
            shape,
            ty: ort::value::TensorElementType::Float32,
            ..
        } => match &shape[..] {
            [1 | -1, 3, h, w] if h == w && *h > 0 => u32::try_from(*h).map_err(|_| {
                SessionError::UnsupportedModel("input dimension exceeds supported range".into())
            })?,
            [1 | -1, 3, -1, -1] => 1280,
            _ => {
                return Err(SessionError::UnsupportedModel(format!(
                    "expected square RGB input [1, 3, H, H], got {shape:?}"
                )));
            }
        },
        _ => {
            return Err(SessionError::UnsupportedModel(
                "expected a float32 input tensor".into(),
            ));
        }
    };

    // Auto-detect labels from model metadata if not provided.
    let labels = if fallback_labels.is_empty() {
        parse_onnx_names(&session).unwrap_or_default()
    } else {
        fallback_labels
    };

    Ok(CreatedOrtSession {
        session,
        input_size,
        labels,
        placement,
    })
}

#[cfg(test)]
mod provider_tests;

#[cfg(test)]
mod tests;
