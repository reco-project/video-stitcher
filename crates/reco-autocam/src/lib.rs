//! Automatic camera control for reco.
//!
//! The intelligence layer. Internal trackers turn noisy per-frame detections
//! into a clean [`WorldState`](reco_core::detect::tracker::WorldState) with
//! stable identities and lifecycle flags; [`panners`] turn that world
//! state into a virtual-camera [`WorldPose`](reco_core::geometry::WorldPose).
//! Detector backends live in `reco-detect` and are wired by [`setup_autocam`].
//!
//! # What this crate owns
//!
//! - Stateful ball tracking and stateless per-class projection implementing
//!   [`Tracker`](reco_core::detect::tracker::Tracker).
//! - Field panning, [`panners::SweepPanner`], and
//!   [`panners::FilePanner`] - camera-motion policies implementing
//!   [`Panner`](reco_core::detect::panner::Panner).
//! - [`RoiFilter`] - one calibration-aware field policy for completed observations, before tracking.
//! - [`TrackingMode`] + [`AutocamConfig`] + [`setup_autocam`] -
//!   orchestration glue a consumer calls once per session.
//!
//! # Safety policy
//!
//! Zero `unsafe` code by construction. All platform / FFI boundaries
//! live in reco-core (wgpu, zero-copy) or reco-detect (ORT, CUDA), so
//! this crate stays in safe Rust. CI enforces via `#![forbid(unsafe_code)]`;
//! introducing `unsafe` here requires a lint override + an explicit
//! PR discussion.
//!
//! # Usage
//!
//! ```rust,no_run
//! use reco_autocam::{AutocamConfig, TrackingMode};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let mut session: reco_core::Session = todo!();
//! let config = AutocamConfig::new("ball_v0.onnx")
//!     .with_tracking_mode(TrackingMode::Field);
//! reco_autocam::setup_autocam(&mut session, &config, 30.0, false)?;
//! # Ok(()) }
//! ```

#![forbid(unsafe_code)]

#[cfg(all(test, feature = "ncnn"))]
mod ncnn_tests;
pub mod panners;
mod roi_filter;
#[cfg(any(feature = "detectors", test))]
mod trackers;
mod tracking_mode;

#[cfg(all(any(feature = "coreml", feature = "ort"), target_os = "macos"))]
use reco_detect::MetalYoloDetector;
#[cfg(all(feature = "ort", target_os = "linux"))]
use reco_detect::OrtGpuDetector;
#[cfg(feature = "tensorrt-native")]
use reco_detect::TrtGpuDetector;

#[cfg(feature = "detectors")]
pub use reco_detect::{DetectorCapabilities, DetectorHead, probe_capabilities};
pub use roi_filter::{RoiAnchor, RoiFilter};
pub use tracking_mode::TrackingMode;

/// Check that a selected model exists before opening processing resources.
///
/// Accepts files and model directories. Loading and backend compatibility are
/// checked separately by the detector; this check does not initialize a runtime.
pub fn validate_model_path(path: &std::path::Path) -> std::io::Result<()> {
    if path.as_os_str().is_empty() || !path.try_exists()? {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("AI model path does not exist: {}", path.display()),
        ));
    }
    Ok(())
}

/// Configuration for the autocam pipeline.
///
/// All fields have sensible defaults. Only `model_path` is required.
///
/// # Example
///
/// ```rust,ignore
/// use reco_autocam::{AutocamConfig, TrackingMode};
///
/// let config = AutocamConfig::new("model.onnx")
///     .with_tracking_mode(TrackingMode::Field)
///     .with_detection_interval(3);
///
/// reco_autocam::setup_autocam(&mut session, &config, 30.0, false)?;
/// ```
#[derive(Debug, Clone)]
pub struct AutocamConfig {
    /// Path to a YOLO model file (.onnx, .engine, .mlmodelc, or NCNN dir).
    pub model_path: std::path::PathBuf,
    /// Tracking strategy (default: Field).
    pub tracking_mode: TrackingMode,
    /// Run detection every N frames (default: 1).
    pub detection_interval: u64,
    /// Whether the source produces P010 (10-bit NV12) frames.
    pub is_10bit: bool,
    /// Field panner tuning. Only used when tracking_mode is Field.
    pub field_panner_config: Option<crate::panners::FieldPannerConfig>,
    /// Detector confidence threshold override. When set, replaces
    /// the default 0.10 threshold. Ball-only models need 0.25+.
    pub confidence_threshold: Option<f32>,
    /// Explicit detector head override for models whose output tensor contract
    /// cannot be inferred unambiguously from metadata alone.
    #[cfg(feature = "detectors")]
    pub detector_head: Option<DetectorHead>,
}

impl AutocamConfig {
    /// Create a new config with the given model path and sensible defaults.
    pub fn new(model_path: impl Into<std::path::PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            tracking_mode: TrackingMode::Field,
            detection_interval: 1,
            is_10bit: false,
            field_panner_config: None,
            confidence_threshold: None,
            #[cfg(feature = "detectors")]
            detector_head: None,
        }
    }

    /// Set the tracking mode.
    pub fn with_tracking_mode(mut self, mode: TrackingMode) -> Self {
        self.tracking_mode = mode;
        self
    }

    /// Set the detection interval.
    pub fn with_detection_interval(mut self, interval: u64) -> Self {
        self.detection_interval = interval;
        self
    }

    /// Mark the source as P010 (10-bit NV12).
    ///
    /// When set, GPU detectors allocate scratch buffers to convert 10-bit
    /// samples to 8-bit NV12 before CUDA preprocessing.
    pub fn with_10bit(mut self, is_10bit: bool) -> Self {
        self.is_10bit = is_10bit;
        self
    }
}

/// Attach the selected camera-control policy and its detector when needed.
///
/// Source dimensions and GPU context come from the target. The caller supplies source FPS and residency. Returns `true` when configured, or `false` when no detector backend is available. Sweep mode requires neither a detector nor a model file.
pub fn setup_autocam(
    target: &mut reco_core::Session,
    config: &AutocamConfig,
    fps: f32,
    source_is_gpu_resident: bool,
) -> Result<bool, Box<dyn std::error::Error>> {
    if config.tracking_mode == TrackingMode::Sweep {
        target.set_panner(Box::new(
            crate::panners::SweepPanner::new(0.8, 10.0)
                .with_zoom(30.0, 90.0, 7.0)
                .with_fps(fps),
        ));
        return Ok(true);
    }
    validate_model_path(&config.model_path)?;
    #[cfg(feature = "detectors")]
    {
        setup_detection(target, config, fps, source_is_gpu_resident)
    }
    #[cfg(not(feature = "detectors"))]
    {
        let _ = (target, config, fps, source_is_gpu_resident);
        log::warn!(
            "Autocam: no detector backend compiled in (enable ort, coreml, coreai, tensorrt-native, or ncnn). \
             Session will run without AI camera control."
        );
        Ok(false)
    }
}

#[cfg(feature = "detectors")]
fn setup_detection(
    target: &mut reco_core::Session,
    config: &AutocamConfig,
    fps: f32,
    source_is_gpu_resident: bool,
) -> Result<bool, Box<dyn std::error::Error>> {
    let Some(detector) = select_detector(target, config, source_is_gpu_resident)? else {
        return Ok(false);
    };
    attach_control(target, config, fps, detector);
    Ok(true)
}

#[cfg(feature = "detectors")]
fn select_detector(
    target: &reco_core::Session,
    config: &AutocamConfig,
    source_is_gpu_resident: bool,
) -> Result<Option<Box<dyn reco_core::detect::detector::Detector>>, Box<dyn std::error::Error>> {
    let sizes = target.source_sizes();
    if sizes.is_empty() {
        return Err("autocam requires input dimensions".into());
    }
    let _ = source_is_gpu_resident;
    #[cfg(any(
        feature = "tensorrt-native",
        all(feature = "ort", target_os = "linux"),
        all(any(feature = "coreml", feature = "ort"), target_os = "macos")
    ))]
    let confidence = config.confidence_threshold.unwrap_or(0.10);

    #[cfg(feature = "tensorrt-native")]
    if source_is_gpu_resident
        && config
            .model_path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("engine"))
    {
        let labels = reco_detect::read_labels_file(config.model_path.with_extension("labels"));
        match TrtGpuDetector::try_new(&config.model_path, sizes, confidence, labels) {
            Ok(Some(detector)) => return Ok(Some(Box::new(detector))),
            Ok(None) => log::warn!("Autocam: CUDA not available, TRT detection disabled"),
            Err(error) => log::warn!("Autocam: TRT detector init failed ({error})"),
        }
    }

    // CUDA input requires a CUDA-compatible inference provider; VAAPI DMA-BUF and other wgpu inputs use SessionDetector::with_wgpu below.
    #[cfg(all(feature = "ort", target_os = "linux"))]
    if source_is_gpu_resident
        && config.detector_head.is_none()
        && target
            .gpu()
            .is_some_and(|gpu| gpu.supports_cuda_zero_copy())
    {
        match OrtGpuDetector::try_new(
            &config.model_path,
            sizes,
            confidence,
            Vec::new(),
            config.is_10bit,
        ) {
            Ok(Some(detector)) => return Ok(Some(Box::new(detector))),
            Ok(None) => log::warn!(
                "Autocam: no CUDA inference provider compiled in, trying portable session detector"
            ),
            Err(error) => log::warn!(
                "Autocam: CUDA detector init failed ({error}), trying portable session detector"
            ),
        }
    }

    #[cfg(all(any(feature = "coreml", feature = "ort"), target_os = "macos"))]
    if source_is_gpu_resident
        && config.detector_head.is_none()
        && let Some(gpu) = target.gpu()
    {
        match MetalYoloDetector::try_new(&config.model_path, gpu, sizes, confidence, Vec::new()) {
            Ok(detector) => return Ok(Some(Box::new(detector))),
            Err(error) => log::warn!(
                "Autocam: Metal detector init failed ({error}), trying portable session detector"
            ),
        }
    }

    #[cfg(feature = "coreai")]
    if config.model_path.extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("aimodel") || ext.eq_ignore_ascii_case("aimodelc")
    }) {
        if reco_detect::is_coreai_available() {
            let session = reco_detect::CoreAiSession::load(
                &config.model_path,
                &reco_detect::CoreAiSessionOptions::default(),
            )?;
            let labels = reco_detect::read_labels_file(config.model_path.with_extension("labels"));
            return build_session_detector(
                Box::new(session),
                SessionHints {
                    labels,
                    preferred_input_size: None,
                    end2end: None,
                },
                config,
                sizes,
                source_is_gpu_resident,
                target,
            );
        }
        #[cfg(all(feature = "coreml", any(target_os = "macos", target_os = "ios")))]
        if let Some(fallback_path) = reco_detect::find_coreml_fallback_sibling(&config.model_path) {
            log::warn!(
                "Autocam: Core AI unavailable on this host; falling back to CoreML sibling {}",
                fallback_path.display()
            );
            let session = reco_detect::CoreMlSession::load(
                &fallback_path,
                &reco_detect::CoreMlSessionOptions::default(),
            )?;
            let mut labels = session.class_names().to_vec();
            if labels.is_empty() {
                labels = reco_detect::read_labels_file(fallback_path.with_extension("labels"));
            }
            return build_session_detector(
                Box::new(session),
                SessionHints {
                    labels,
                    preferred_input_size: None,
                    end2end: None,
                },
                config,
                sizes,
                source_is_gpu_resident,
                target,
            );
        }
        return Err(
            "Core AI model requires macOS 27+ / iOS 27+ (or a sibling .mlmodelc/.mlpackage bundle for CoreML fallback)"
                .into(),
        );
    }

    #[cfg(all(feature = "coreml", any(target_os = "macos", target_os = "ios")))]
    if config.model_path.extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("mlmodelc") || ext.eq_ignore_ascii_case("mlpackage")
    }) {
        let session = reco_detect::CoreMlSession::load(
            &config.model_path,
            &reco_detect::CoreMlSessionOptions::default(),
        )?;
        let labels = session.class_names().to_vec();
        return build_session_detector(
            Box::new(session),
            SessionHints {
                labels,
                preferred_input_size: None,
                end2end: None,
            },
            config,
            sizes,
            source_is_gpu_resident,
            target,
        );
    }

    #[cfg(feature = "ncnn")]
    if config.model_path.is_dir() {
        if source_is_gpu_resident {
            return Err("NCNN requires host YUV frames; select host-memory decoding".into());
        }
        match reco_detect::NcnnYoloDetector::new(
            &config.model_path,
            640,
            config.confidence_threshold.unwrap_or(0.25),
            Vec::new(),
        ) {
            Ok(detector) => return Ok(Some(Box::new(detector))),
            Err(error) => {
                log::warn!("Autocam: NCNN detector init failed ({error}), trying ORT fallback")
            }
        }
    }

    #[cfg(feature = "ort")]
    {
        let options = reco_detect::OrtSessionOptions {
            dxgi_adapter_index: target.gpu().and_then(|g| g.dxgi_adapter_index()),
            ..Default::default()
        };
        let session = reco_detect::OrtSession::load(&config.model_path, &options)?;
        let hints = SessionHints {
            labels: session.class_names().to_vec(),
            preferred_input_size: session.preferred_input_size(),
            end2end: session.is_end2end(),
        };
        build_session_detector(
            Box::new(session),
            hints,
            config,
            sizes,
            source_is_gpu_resident,
            target,
        )
    }

    #[cfg(not(feature = "ort"))]
    {
        log::warn!(
            "Autocam: no detector available for model {} and selected input residency",
            config.model_path.display()
        );
        Ok(None)
    }
}

#[cfg(any(
    feature = "ort",
    feature = "coreai",
    all(feature = "coreml", any(target_os = "macos", target_os = "ios"))
))]
struct SessionHints {
    labels: Vec<String>,
    preferred_input_size: Option<(u32, u32)>,
    end2end: Option<bool>,
}

#[cfg(any(
    feature = "ort",
    feature = "coreai",
    all(feature = "coreml", any(target_os = "macos", target_os = "ios"))
))]
fn build_session_detector(
    session: Box<dyn reco_core::detect::inference::InferenceSession>,
    mut hints: SessionHints,
    config: &AutocamConfig,
    sizes: &[(u32, u32)],
    source_is_gpu_resident: bool,
    target: &reco_core::Session,
) -> Result<Option<Box<dyn reco_core::detect::detector::Detector>>, Box<dyn std::error::Error>> {
    let confidence = config.confidence_threshold.unwrap_or(0.10);
    if hints.labels.is_empty() {
        hints.labels = reco_detect::read_labels_file(config.model_path.with_extension("labels"));
    }
    let head = match &config.detector_head {
        Some(head) => head.clone(),
        None => reco_detect::infer_detector_head_with_end2end(
            session.as_ref(),
            confidence,
            &hints.labels,
            hints.end2end,
        )?,
    };
    let default_size = hints.preferred_input_size.unwrap_or((1280, 1280));
    let mut detector = reco_detect::SessionDetector::with_default_input_size(
        session,
        head,
        hints.labels,
        default_size,
    )?
    .with_source_sizes(sizes.to_vec())?;
    detector.warmup()?;
    if source_is_gpu_resident && let Some(gpu) = target.gpu() {
        detector = detector.with_wgpu(gpu.clone())?;
    }
    Ok(Some(Box::new(detector)))
}

#[cfg(feature = "detectors")]
fn attach_control(
    target: &mut reco_core::Session,
    config: &AutocamConfig,
    fps: f32,
    detector: Box<dyn reco_core::detect::detector::Detector>,
) {
    // Read metadata from the selected, loaded detector so inference, tracking and ROI use one class interpretation.
    let names = detector.class_names().unwrap_or(&[]);
    let ball = resolve_or(names, &["ball", "sports ball"], 32);
    let person = resolve_class_id(names, &["person"]);
    let roi_player = roi_player_class(names);
    log::info!(
        "Autocam: {} detector (provider={}), ball={ball}, person={person:?}",
        detector.name(),
        detector.execution_provider(),
    );

    let filter = match roi_player {
        Some(class) => RoiFilter::default().with_class_anchor(class, RoiAnchor::Bottom),
        None => RoiFilter::default(),
    };
    target.set_detection_filter(Some(Box::new(filter)));
    target.set_detector(detector);
    target
        .telemetry_mut()
        .set_model_class(reco_core::telemetry::classify_model_family(
            &config.model_path,
        ));
    target.set_detection_interval(config.detection_interval);

    match config.tracking_mode {
        TrackingMode::Field => {
            target.set_ball_tracker(Box::new(
                crate::trackers::BallTracker::new(ball).with_max_jump_rad(0.8),
            ));
            if let Some(person) = person {
                target.set_player_tracker(Box::new(crate::trackers::ClassProvider::new(person)));
            }
            let panner = config
                .field_panner_config
                .clone()
                .unwrap_or_else(crate::panners::FieldPannerConfig::broadcast);
            target.set_panner(Box::new(crate::panners::FieldPanner::with_config(
                fps, panner,
            )));
        }
        TrackingMode::Ball => {
            target.set_ball_tracker(Box::new(
                crate::trackers::BallTracker::new(ball).with_max_jump_rad(0.5),
            ));
            let mut panner = config.field_panner_config.clone().unwrap_or_default();
            // Ball-only mode has no player cluster to mix with.
            panner.ball_weight = 1.0;
            target.set_panner(Box::new(crate::panners::FieldPanner::with_config(
                fps, panner,
            )));
        }
        TrackingMode::Sweep => unreachable!("sweep does not initialize detection"),
    }
}

/// Resolve a class label to its ID from the model's label list, by name
/// (case-insensitive), trying each candidate in order.
///
/// Returns `None` when the model names none of the candidates - the
/// caller decides whether to fall back to a default id or to skip the
/// class entirely (e.g. don't attach a player provider for a model with
/// no player class). This is the signal that drives field-mode's
/// adaptive wiring.
#[cfg(feature = "detectors")]
fn resolve_class_id(class_names: &[String], candidates: &[&str]) -> Option<u16> {
    candidates.iter().find_map(|candidate| {
        class_names
            .iter()
            .position(|name| name.eq_ignore_ascii_case(candidate))
            .map(|idx| idx as u16)
    })
}

/// [`resolve_class_id`] with a COCO-index fallback for the ball tracker. Logs when the fallback is used so a mislabeled or label-less model is visible.
#[cfg(feature = "detectors")]
fn resolve_or(class_names: &[String], candidates: &[&str], default_id: u16) -> u16 {
    resolve_class_id(class_names, candidates).unwrap_or_else(|| {
        log::warn!(
            "Class '{}' not found in model labels; using COCO default id {default_id}",
            candidates[0]
        );
        default_id
    })
}

#[cfg(feature = "detectors")]
fn roi_player_class(class_names: &[String]) -> Option<u16> {
    resolve_class_id(class_names, &["person"]).or_else(|| class_names.is_empty().then_some(0))
}

#[cfg(all(test, feature = "detectors"))]
mod setup_tests;

#[cfg(test)]
mod model_path_tests {
    use super::validate_model_path;

    #[test]
    fn accepts_files_and_model_directories_without_loading_them() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.onnx");
        std::fs::write(&model, b"not a valid model").unwrap();
        assert!(validate_model_path(&model).is_ok());
        assert!(validate_model_path(dir.path()).is_ok());
    }

    #[test]
    fn rejects_missing_and_empty_paths() {
        let dir = tempfile::tempdir().unwrap();
        for path in [dir.path().join("missing.onnx"), std::path::PathBuf::new()] {
            let error = validate_model_path(&path).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
            assert!(error.to_string().contains("AI model path does not exist"));
        }
    }
}
