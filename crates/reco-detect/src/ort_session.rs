//! Shared ORT session creation and caching utilities.
//!
//! Used by `CpuYoloDetector`, `OrtGpuDetector`, and
//! `MetalYoloDetector` (macOS) to avoid duplicating session builder
//! setup and model metadata extraction.

use std::path::Path;
#[cfg(any(feature = "tensorrt", feature = "coreml"))]
use std::path::PathBuf;

use ort::session::Session;
use ort::session::builder::SessionBuilder;

use crate::detectors::cpu::parse_onnx_names;
use crate::probe::AiProbeResult;

#[cfg(feature = "tensorrt")]
mod cache;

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
#[cfg(any(feature = "tensorrt", feature = "coreml"))]
fn reco_cache_dir(subdir: &str) -> PathBuf {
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
    for (name, supports_cuda, provider) in configured_providers(model_path)? {
        if cuda_input && !supports_cuda {
            continue;
        }
        builder = match builder.with_execution_providers([provider.error_on_failure()]) {
            Ok(builder) => {
                log::info!("ORT: {name} execution provider registered");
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
) -> Result<Vec<(&'static str, bool, ort::ep::ExecutionProviderDispatch)>, SessionError> {
    use crate::catalog::{ALL_DETECTOR_BACKENDS, OrtExecutionProvider};

    #[cfg(not(feature = "tensorrt"))]
    let _ = model_path;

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
            OrtExecutionProvider::CoreMl => {
                #[cfg(feature = "coreml")]
                {
                    let cache = reco_cache_dir("coreml-cache");
                    Some(
                        ort::ep::CoreML::default()
                            .with_compute_units(ort::ep::coreml::ComputeUnits::All)
                            .with_model_cache_dir(cache.to_string_lossy())
                            .build(),
                    )
                }
                #[cfg(not(feature = "coreml"))]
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
                    Some(ort::ep::DirectML::default().build())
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

fn create_session(
    model_path: &Path,
    fallback_labels: Vec<String>,
    cuda_input: bool,
) -> Result<CreatedOrtSession, SessionError> {
    if let Some(msg) = crate::detectors::uncompiled_coreml_package_error(model_path) {
        return Err(SessionError::UnsupportedModel(msg));
    }
    let (mut builder, report) = session_builder(cuda_input, Some(model_path))?;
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
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn create_ort_session_nonexistent_model_returns_error() {
        let path = PathBuf::from("/tmp/this_model_does_not_exist_12345.onnx");
        let result = create_ort_session(&path, Vec::new());
        assert!(
            result.is_err(),
            "loading a nonexistent model should return an error"
        );
    }

    #[test]
    fn create_ort_session_rejects_uncompiled_mlpackage_with_compiler_hint() {
        let err = create_ort_session(Path::new("models/ball.mlpackage"), Vec::new())
            .err()
            .expect(".mlpackage must be rejected before entering ORT");
        assert!(
            matches!(err, SessionError::UnsupportedModel(_)),
            "expected UnsupportedModel, got {err:?}"
        );
        let msg = err.to_string();
        assert!(msg.contains("xcrun coremlcompiler compile"), "{msg}");
        assert!(msg.contains("ball.mlmodelc"), "{msg}");
    }

    #[test]
    fn ort_gate_returns_same_verdict_on_repeat_calls() {
        // The second call must return (not deadlock) and agree with the
        // first - the load-dynamic missing-library case wedges ort's
        // once-lock if Session::builder is entered twice (#446).
        let first = ort_runtime_available();
        let second = ort_runtime_available();
        assert_eq!(first.is_ok(), second.is_ok());
    }

    #[test]
    fn ort_api_version_matches_pinned_desktop_runtime() {
        // Desktop packaging (`scripts/*-desktop.json`, `release.yml`) pins
        // ONNX Runtime 1.24.4. Keep ort's C API target at 24 unless the
        // bundled runtimes are upgraded in lockstep.
        assert_eq!(ort::MINOR_VERSION, 24);
    }

    #[test]
    fn summarize_ep_placement_covers_pure_gpu_full_cpu_fallback_and_mixed_gpu_cpu() {
        let trt_cuda_report = AiProbeResult {
            providers: vec!["TensorRT".into(), "CUDA".into(), "CPU".into()],
            errors: Vec::new(),
        };

        // (a) Pure GPU placement (single GPU EP and multi-EP GPU placement).
        let pure_cuda = summarize_ep_placement(
            Some(&[("CUDAExecutionProvider".into(), 10)]),
            &AiProbeResult {
                providers: vec!["CUDA".into(), "CPU".into()],
                errors: vec!["TensorRT: missing nvinfer".into()],
            },
        );
        assert_eq!(pure_cuda.kind, PlacementKind::AcceleratedOnly);
        assert_eq!(pure_cuda.label, "CUDA");
        assert_eq!(
            pure_cuda.assigned,
            vec![ProviderNodeCount {
                provider: "CUDA".into(),
                nodes: 10,
            }]
        );

        let pure_multi = summarize_ep_placement(
            Some(&[
                ("TensorrtExecutionProvider".into(), 2),
                ("CUDAExecutionProvider".into(), 8),
            ]),
            &trt_cuda_report,
        );
        assert_eq!(pure_multi.kind, PlacementKind::AcceleratedOnly);
        assert_eq!(pure_multi.label, "TensorRT + CUDA");
        assert_eq!(
            pure_multi.assigned,
            vec![
                ProviderNodeCount {
                    provider: "TensorRT".into(),
                    nodes: 2,
                },
                ProviderNodeCount {
                    provider: "CUDA".into(),
                    nodes: 8,
                },
            ]
        );

        // (b) Pure CPU fallback (registered GPU EP received 0 nodes, or all GPU EPs failed).
        let silent_cpu_fallback = summarize_ep_placement(
            Some(&[
                ("CUDAExecutionProvider".into(), 0),
                ("CPUExecutionProvider".into(), 12),
            ]),
            &trt_cuda_report,
        );
        assert_eq!(silent_cpu_fallback.kind, PlacementKind::FullCpuFallback);
        assert_eq!(silent_cpu_fallback.label, "CPU (fallback)");
        assert_eq!(
            silent_cpu_fallback.assigned,
            vec![ProviderNodeCount {
                provider: "CPU".into(),
                nodes: 12,
            }]
        );

        let failed_gpu_fallback = summarize_ep_placement(
            Some(&[("CPU".into(), 5)]),
            &AiProbeResult {
                providers: vec!["CPU".into()],
                errors: vec!["TensorRT: missing".into(), "CUDA: failed".into()],
            },
        );
        assert_eq!(failed_gpu_fallback.kind, PlacementKind::FullCpuFallback);
        assert_eq!(failed_gpu_fallback.label, "CPU (fallback)");
        assert_eq!(
            failed_gpu_fallback.assigned,
            vec![ProviderNodeCount {
                provider: "CPU".into(),
                nodes: 5,
            }]
        );

        // Pure CPU build with no GPU provider failures.
        let pure_cpu = summarize_ep_placement(
            Some(&[("CPU".into(), 5)]),
            &AiProbeResult {
                providers: vec!["CPU".into()],
                errors: Vec::new(),
            },
        );
        assert_eq!(pure_cpu.kind, PlacementKind::CpuOnly);
        assert_eq!(pure_cpu.label, "CPU");
        assert_eq!(
            pure_cpu.assigned,
            vec![ProviderNodeCount {
                provider: "CPU".into(),
                nodes: 5,
            }]
        );

        // (c) Mixed GPU + CPU placement preserves all providers and exact node counts,
        //     surfacing partial CPU fallback without claiming full CPU fallback or hiding CPU.
        let mixed = summarize_ep_placement(
            Some(&[
                ("CPUExecutionProvider".into(), 2),
                ("TensorrtExecutionProvider".into(), 1),
                ("CUDAExecutionProvider".into(), 3),
                ("CUDAExecutionProvider".into(), 1),
            ]),
            &trt_cuda_report,
        );
        assert_eq!(mixed.kind, PlacementKind::MixedWithCpuFallback);
        assert_eq!(
            mixed.label,
            "TensorRT=1 + CUDA=4 + CPU=2 (partial CPU fallback)"
        );
        assert_ne!(mixed.label, "CPU (fallback)");
        assert_eq!(
            mixed.assigned,
            vec![
                ProviderNodeCount {
                    provider: "TensorRT".into(),
                    nodes: 1,
                },
                ProviderNodeCount {
                    provider: "CUDA".into(),
                    nodes: 4,
                },
                ProviderNodeCount {
                    provider: "CPU".into(),
                    nodes: 2,
                },
            ]
        );

        // Assignment info unavailable: label honestly as registered rather than active.
        let registered_only = summarize_ep_placement(None, &trt_cuda_report);
        assert_eq!(registered_only.kind, PlacementKind::RegisteredOnly);
        assert_eq!(registered_only.label, "TensorRT + CUDA (registered)");
        assert!(registered_only.assigned.is_empty());

        assert_eq!(
            normalize_ort_ep_name("TensorrtExecutionProvider"),
            "TensorRT"
        );
        assert_eq!(normalize_ort_ep_name("CUDAExecutionProvider"), "CUDA");
        assert_eq!(normalize_ort_ep_name("CoreMLExecutionProvider"), "CoreML");
        assert_eq!(normalize_ort_ep_name("DmlExecutionProvider"), "DirectML");
        assert_eq!(normalize_ort_ep_name("CPUExecutionProvider"), "CPU");
    }

    #[test]
    fn ep_placement_summary_canonicalizes_accelerator_ordering() {
        let report_trt_first = AiProbeResult {
            providers: vec!["TensorRT".into(), "CUDA".into(), "CPU".into()],
            errors: Vec::new(),
        };
        let report_cuda_first = AiProbeResult {
            providers: vec!["CUDA".into(), "TensorRT".into(), "CPU".into()],
            errors: Vec::new(),
        };

        // Reversed [CUDA, TensorRT] vs [TensorRT, CUDA] produce identical labels and vectors.
        let a = summarize_ep_placement(
            Some(&[
                ("CUDAExecutionProvider".into(), 8),
                ("TensorrtExecutionProvider".into(), 2),
            ]),
            &report_cuda_first,
        );
        let b = summarize_ep_placement(
            Some(&[
                ("TensorrtExecutionProvider".into(), 2),
                ("CUDAExecutionProvider".into(), 8),
            ]),
            &report_trt_first,
        );
        assert_eq!(a.kind, PlacementKind::AcceleratedOnly);
        assert_eq!(a.label, "TensorRT + CUDA");
        assert_eq!(a.label, b.label);
        assert_eq!(a.assigned, b.assigned);
        assert_eq!(
            a.assigned,
            vec![
                ProviderNodeCount {
                    provider: "TensorRT".into(),
                    nodes: 2,
                },
                ProviderNodeCount {
                    provider: "CUDA".into(),
                    nodes: 8,
                },
            ]
        );

        // Mixed GPU + CPU permutations also match identically, with CPU always last.
        let mixed_a = summarize_ep_placement(
            Some(&[
                ("CPUExecutionProvider".into(), 3),
                ("CUDAExecutionProvider".into(), 7),
                ("TensorrtExecutionProvider".into(), 4),
            ]),
            &report_cuda_first,
        );
        let mixed_b = summarize_ep_placement(
            Some(&[
                ("TensorrtExecutionProvider".into(), 4),
                ("CPUExecutionProvider".into(), 3),
                ("CUDAExecutionProvider".into(), 7),
            ]),
            &report_trt_first,
        );
        assert_eq!(mixed_a.kind, PlacementKind::MixedWithCpuFallback);
        assert_eq!(
            mixed_a.label,
            "TensorRT=4 + CUDA=7 + CPU=3 (partial CPU fallback)"
        );
        assert_eq!(mixed_a.label, mixed_b.label);
        assert_eq!(mixed_a.assigned, mixed_b.assigned);

        // Full canonical precedence: TensorRT -> CUDA -> CoreML -> DirectML -> others lex -> CPU.
        let full = summarize_ep_placement(
            Some(&[
                ("ROCMExecutionProvider".into(), 1),
                ("CPUExecutionProvider".into(), 2),
                ("DmlExecutionProvider".into(), 3),
                ("OpenVINOExecutionProvider".into(), 4),
                ("CoreMLExecutionProvider".into(), 5),
                ("CUDAExecutionProvider".into(), 6),
                ("TensorrtExecutionProvider".into(), 7),
            ]),
            &report_trt_first,
        );
        let providers: Vec<&str> = full.assigned.iter().map(|p| p.provider.as_str()).collect();
        assert_eq!(
            providers,
            vec![
                "TensorRT", "CUDA", "CoreML", "DirectML", "OpenVINO", "ROCM", "CPU"
            ]
        );

        // Registered-only fallback also canonicalizes provider order.
        let reg_a = summarize_ep_placement(None, &report_cuda_first);
        let reg_b = summarize_ep_placement(None, &report_trt_first);
        assert_eq!(reg_a.label, "TensorRT + CUDA (registered)");
        assert_eq!(reg_a.label, reg_b.label);
    }

    #[test]
    fn post_load_ep_graph_assignment_reports_real_ort_nodes() {
        if ort_runtime_available().is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("identity.onnx");
        std::fs::write(&model, provider_tests::IDENTITY).unwrap();
        let created = create_ort_session(&model, Vec::new()).unwrap();
        let assigned = assigned_execution_providers(&created.session).unwrap();
        assert!(
            !assigned.is_empty(),
            "ORT 1.24 should report post-load graph assignment when enabled"
        );
        assert!(
            !created.placement.assigned.is_empty(),
            "EpPlacementSummary should preserve post-load provider node counts"
        );
        assert_ne!(
            created.placement.kind,
            PlacementKind::RegisteredOnly,
            "expected post-load assigned EP rather than pre-load registered fallback, got {}",
            created.placement.label
        );
    }
}
