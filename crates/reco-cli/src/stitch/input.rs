//! Live input policy at the command boundary; execution stays in reco-io.

use std::time::Duration;

use reco_io::{RtspConfig, SourceSpec};

/// Frame-packed input layout for a single stacked video file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputLayout {
    /// Vertical stack (`N` rows × `1` column, matching `--replay` and `ffmpeg vstack`).
    VStack,
    /// Horizontal stack (`1` row × `N` columns, matching `ffmpeg hstack`).
    HStack,
    /// Explicit row-major grid (`rows` × `cols`, where `rows * cols >= camera_count`).
    Grid {
        /// Number of tile rows.
        rows: u32,
        /// Number of tile columns.
        cols: u32,
    },
}

impl InputLayout {
    /// Resolve `(rows, cols)` for a calibration with `camera_count` logical cameras.
    pub(crate) fn resolve_grid(self, camera_count: usize) -> anyhow::Result<(u32, u32)> {
        let count_u32 = u32::try_from(camera_count)
            .map_err(|_| anyhow::anyhow!("camera count {camera_count} exceeds u32 range"))?;
        anyhow::ensure!(
            count_u32 >= 1,
            "calibration must define at least 1 camera for --input-layout"
        );
        match self {
            Self::VStack => Ok((count_u32, 1)),
            Self::HStack => Ok((1, count_u32)),
            Self::Grid { rows, cols } => {
                let capacity = (rows as usize).saturating_mul(cols as usize);
                anyhow::ensure!(
                    capacity >= camera_count,
                    "--input-layout {rows}x{cols} holds {capacity} tile(s), but calibration requires {camera_count} camera(s)"
                );
                Ok((rows, cols))
            }
        }
    }
}

/// Parse `--input-layout`: `vstack`, `hstack`, or `ROWSxCOLS` (e.g. `2x1`, `1x2`, `2x2`).
pub(crate) fn parse_input_layout(raw: &str) -> Result<InputLayout, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    match trimmed.as_str() {
        "vstack" => Ok(InputLayout::VStack),
        "hstack" => Ok(InputLayout::HStack),
        other => {
            let (rows_s, cols_s) = other.split_once('x').ok_or_else(|| {
                format!(
                    "invalid --input-layout '{raw}': expected vstack, hstack, or ROWSxCOLS (e.g. 2x1, 1x2, 2x2)"
                )
            })?;
            let rows: u32 = rows_s.parse().map_err(|_| {
                format!("invalid row count in --input-layout '{raw}': expected positive integer")
            })?;
            let cols: u32 = cols_s.parse().map_err(|_| {
                format!("invalid column count in --input-layout '{raw}': expected positive integer")
            })?;
            if rows == 0 || cols == 0 {
                return Err(format!(
                    "invalid --input-layout '{raw}': rows and cols must be at least 1"
                ));
            }
            Ok(InputLayout::Grid { rows, cols })
        }
    }
}

/// Build a [`SourceSpec`] from CLI inputs and optional frame-packed layout.
pub(crate) fn build_file_or_stacked_spec(
    inputs: &[String],
    input_layout: Option<InputLayout>,
    camera_count: usize,
) -> anyhow::Result<SourceSpec> {
    let spec = SourceSpec::parse_inputs(inputs)?;
    let Some(layout) = input_layout else {
        return Ok(spec);
    };
    let SourceSpec::Files { inputs: files, .. } = spec else {
        anyhow::bail!("--input-layout only supports local file inputs (not RTSP streams)");
    };
    anyhow::ensure!(
        files.len() == 1,
        "--input-layout expects a single frame-packed input file, got {}",
        files.len()
    );
    anyhow::ensure!(
        !files[0].is_chained(),
        "--input-layout does not support ';'-chained multi-segment inputs"
    );
    let (rows, cols) = layout.resolve_grid(camera_count)?;
    Ok(SourceSpec::stacked_file(
        files[0].first().to_path_buf(),
        rows,
        cols,
        camera_count,
    )?)
}

/// Parse one selected camera's encoded audio, or an explicit opt-out.
pub(crate) fn parse_audio_source(value: &str) -> Result<reco_io::output::AudioMode, String> {
    if value == "none" {
        return Ok(reco_io::output::AudioMode::Disabled);
    }
    value
        .parse()
        .map(reco_io::output::AudioMode::CopyFrom)
        .map_err(|_| "expected a zero-based input index or 'none'".into())
}

/// Parse `--audio-delay-ms`: `auto` or finite signed milliseconds within `±60000`.
pub(crate) fn parse_audio_delay_ms(value: &str) -> Result<reco_io::output::AudioDelaySync, String> {
    value.parse()
}

/// Parse `--audio-highpass`: finite cutoff frequency in `20.0..=500.0` Hz.
pub(crate) fn parse_audio_highpass(value: &str) -> Result<f32, String> {
    let hz: f32 = value
        .trim()
        .parse()
        .map_err(|_| format!("invalid --audio-highpass '{value}': expected Hz in 20.0..=500.0"))?;
    reco_io::output::AudioCleanupConfig {
        highpass_hz: Some(hz),
        leveler: false,
    }
    .validate()?;
    Ok(hz)
}

/// Resolve CLI audio cleanup flags into an [`reco_io::output::AudioCleanupConfig`].
pub(crate) fn resolve_audio_cleanup(
    audio_cleanup: bool,
    audio_highpass: Option<f32>,
    audio_level: bool,
) -> reco_io::output::AudioCleanupConfig {
    reco_io::output::AudioCleanupConfig {
        highpass_hz: audio_highpass
            .or_else(|| audio_cleanup.then_some(reco_io::output::DEFAULT_WIND_HIGHPASS_HZ)),
        leveler: audio_level || audio_cleanup,
    }
}

/// RTSP controls for the existing stitch command.
#[derive(clap::Args)]
#[cfg_attr(test, derive(Default))]
#[group(skip)]
pub(crate) struct LiveInputArgs {
    /// RTSP output cadence, e.g. 30 or 30000/1001. Required for RTSP input.
    #[arg(long, value_parser = reco_io::source::parse_fps_rational, requires = "rtsp_offsets_us", conflicts_with_all = ["start_time", "end_time", "sync_offset"])]
    rtsp_fps: Option<(u32, u32)>,

    /// One media timestamp offset per input, comma-separated in microseconds. Zero assumes an already shared timestamp origin; arrival order cannot synchronize cameras.
    #[arg(
        long,
        value_delimiter = ',',
        allow_hyphen_values = true,
        requires = "rtsp_fps"
    )]
    rtsp_offsets_us: Vec<i64>,

    /// Maximum wait for an RTSP output slot in milliseconds.
    #[arg(long, default_value_t = 150, requires = "rtsp_fps")]
    rtsp_wait_ms: u32,

    /// Maximum capture-time spread for a new matched RTSP image set in milliseconds.
    #[arg(long, default_value_t = 40, requires = "rtsp_fps")]
    rtsp_skew_ms: u32,

    /// Maximum RTSP image reuse age on the mapped media timeline in milliseconds.
    #[arg(long, default_value_t = 500, requires = "rtsp_fps")]
    rtsp_max_age_ms: u32,

    /// Pending images per camera in each RTSP decode and selection queue.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..), requires = "rtsp_fps")]
    rtsp_queue: u32,

    /// RTSP initial-image deadline in milliseconds.
    #[arg(long, default_value_t = 5000, value_parser = clap::value_parser!(u32).range(1..), requires = "rtsp_fps")]
    rtsp_open_timeout_ms: u32,

    /// RTSP decoded-image read deadline in milliseconds.
    #[arg(long, default_value_t = 2000, value_parser = clap::value_parser!(u32).range(1..), requires = "rtsp_fps")]
    rtsp_read_timeout_ms: u32,
}

impl LiveInputArgs {
    pub(super) fn source_spec(
        &self,
        inputs: &[String],
        input_layout: Option<InputLayout>,
        camera_count: usize,
    ) -> anyhow::Result<SourceSpec> {
        let mut spec = build_file_or_stacked_spec(inputs, input_layout, camera_count)?;
        if spec.is_file() {
            anyhow::ensure!(self.rtsp_fps.is_none(), "RTSP options require RTSP inputs");
            return Ok(spec);
        }

        let fps = self.rtsp_fps.ok_or_else(|| {
            anyhow::anyhow!("RTSP input requires --rtsp-fps and --rtsp-offsets-us")
        })?;
        anyhow::ensure!(
            self.rtsp_offsets_us.len() == spec.camera_count(),
            "--rtsp-offsets-us needs one offset per RTSP input"
        );
        anyhow::ensure!(
            self.rtsp_max_age_ms >= self.rtsp_skew_ms,
            "--rtsp-max-age-ms must be at least --rtsp-skew-ms"
        );
        let config = RtspConfig {
            fps,
            synchronization: reco_io::frame_sync::Config {
                wait_us: i64::from(self.rtsp_wait_ms) * 1000,
                skew_us: i64::from(self.rtsp_skew_ms) * 1000,
                max_age_us: i64::from(self.rtsp_max_age_ms) * 1000,
                capacity: self.rtsp_queue as usize,
            },
            open_timeout: Duration::from_millis(u64::from(self.rtsp_open_timeout_ms)),
            read_timeout: Duration::from_millis(u64::from(self.rtsp_read_timeout_ms)),
            software_decode: false,
        };
        spec = spec
            .with_rtsp_config(config)?
            .with_rtsp_offsets(&self.rtsp_offsets_us)?;
        log::info!(
            "RTSP video input: {}/{}, wait={} ms, skew={} ms, max age={} ms, queue={}; available selected audio follows the same connection",
            fps.0,
            fps.1,
            self.rtsp_wait_ms,
            self.rtsp_skew_ms,
            self.rtsp_max_age_ms,
            self.rtsp_queue
        );
        Ok(spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn audio_selection_is_one_camera_or_explicitly_disabled() {
        use reco_io::output::AudioMode;
        let base = ["reco", "stitch", "a.mp4", "b.mp4", "-c", "cal.json"];
        for (text, expected) in [("0", Some(0)), ("1", Some(1)), ("none", None)] {
            let parsed =
                crate::Cli::try_parse_from(base.into_iter().chain(["--audio-source", text]))
                    .unwrap();
            let crate::Commands::Stitch { audio_source, .. } = parsed.command else {
                panic!("stitch");
            };
            match (audio_source, expected) {
                (AudioMode::CopyFrom(actual), Some(expected)) => assert_eq!(actual, expected),
                (AudioMode::Disabled, None) => {}
                _ => panic!("audio selection changed"),
            }
        }
        for value in ["-1", "all", "0,1", "1.5", ""] {
            assert!(parse_audio_source(value).is_err());
        }
    }

    #[test]
    fn audio_mute_and_delay_flags_parse_and_validate() {
        use reco_io::output::AudioDelaySync;
        let base = ["reco", "stitch", "a.mp4", "b.mp4", "-c", "cal.json"];

        let parsed = crate::Cli::try_parse_from(base).unwrap();
        let crate::Commands::Stitch {
            mute_local,
            mute_live,
            audio_delay_ms,
            ..
        } = parsed.command
        else {
            panic!("stitch");
        };
        assert!(!mute_local);
        assert!(!mute_live);
        assert_eq!(audio_delay_ms, AudioDelaySync::Auto);

        let parsed = crate::Cli::try_parse_from(base.into_iter().chain([
            "--mute-local",
            "--mute-live",
            "--audio-delay-ms",
            "-250.5",
        ]))
        .unwrap();
        let crate::Commands::Stitch {
            mute_local,
            mute_live,
            audio_delay_ms,
            ..
        } = parsed.command
        else {
            panic!("stitch");
        };
        assert!(mute_local);
        assert!(mute_live);
        assert_eq!(audio_delay_ms, AudioDelaySync::ManualMs(-250.5));

        let parsed =
            crate::Cli::try_parse_from(base.into_iter().chain(["--audio-delay-ms", "150"]))
                .unwrap();
        let crate::Commands::Stitch { audio_delay_ms, .. } = parsed.command else {
            panic!("stitch");
        };
        assert_eq!(audio_delay_ms, AudioDelaySync::ManualMs(150.0));

        for bad in ["NaN", "inf", "-inf", "70000", "-70000", "abc"] {
            assert!(
                crate::Cli::try_parse_from(base.into_iter().chain(["--audio-delay-ms", bad]))
                    .is_err(),
                "expected error for --audio-delay-ms {bad}"
            );
        }
    }

    #[test]
    fn audio_cleanup_flags_parse_resolve_and_validate_on_stitch_and_project() {
        use reco_io::output::{AudioCleanupConfig, DEFAULT_WIND_HIGHPASS_HZ};
        let base = ["reco", "stitch", "a.mp4", "b.mp4", "-c", "cal.json"];

        // Default: cleanup disabled.
        let parsed = crate::Cli::try_parse_from(base).unwrap();
        let crate::Commands::Stitch {
            audio_cleanup,
            audio_highpass,
            audio_level,
            ..
        } = parsed.command
        else {
            panic!("stitch");
        };
        assert_eq!(
            resolve_audio_cleanup(audio_cleanup, audio_highpass, audio_level),
            AudioCleanupConfig::default()
        );

        // --audio-cleanup shorthand -> 100 Hz HPF + leveler.
        let parsed =
            crate::Cli::try_parse_from(base.into_iter().chain(["--audio-cleanup"])).unwrap();
        let crate::Commands::Stitch {
            audio_cleanup,
            audio_highpass,
            audio_level,
            ..
        } = parsed.command
        else {
            panic!("stitch");
        };
        assert_eq!(
            resolve_audio_cleanup(audio_cleanup, audio_highpass, audio_level),
            AudioCleanupConfig::standard()
        );

        // --audio-highpass 120 alone -> 120 Hz HPF, no leveler.
        let parsed =
            crate::Cli::try_parse_from(base.into_iter().chain(["--audio-highpass", "120"]))
                .unwrap();
        let crate::Commands::Stitch {
            audio_cleanup,
            audio_highpass,
            audio_level,
            ..
        } = parsed.command
        else {
            panic!("stitch");
        };
        assert_eq!(
            resolve_audio_cleanup(audio_cleanup, audio_highpass, audio_level),
            AudioCleanupConfig {
                highpass_hz: Some(120.0),
                leveler: false,
            }
        );

        // --audio-level alone -> no HPF, leveler enabled.
        let parsed = crate::Cli::try_parse_from(base.into_iter().chain(["--audio-level"])).unwrap();
        let crate::Commands::Stitch {
            audio_cleanup,
            audio_highpass,
            audio_level,
            ..
        } = parsed.command
        else {
            panic!("stitch");
        };
        assert_eq!(
            resolve_audio_cleanup(audio_cleanup, audio_highpass, audio_level),
            AudioCleanupConfig {
                highpass_hz: None,
                leveler: true,
            }
        );

        // --audio-cleanup + --audio-highpass 160 -> overrides 100 Hz default while keeping leveler.
        let parsed = crate::Cli::try_parse_from(base.into_iter().chain([
            "--audio-cleanup",
            "--audio-highpass",
            "160",
        ]))
        .unwrap();
        let crate::Commands::Stitch {
            audio_cleanup,
            audio_highpass,
            audio_level,
            ..
        } = parsed.command
        else {
            panic!("stitch");
        };
        assert_eq!(
            resolve_audio_cleanup(audio_cleanup, audio_highpass, audio_level),
            AudioCleanupConfig {
                highpass_hz: Some(160.0),
                leveler: true,
            }
        );
        assert_eq!(DEFAULT_WIND_HIGHPASS_HZ, 100.0);

        // Invalid highpass values rejected on both `reco stitch` and `reco project stitch`.
        let proj_base = [
            "reco",
            "project",
            "stitch",
            "reco-project.json",
            "-o",
            "out.mp4",
        ];
        for bad in [
            "0", "5", "19.9", "500.1", "999", "NaN", "inf", "-inf", "abc",
        ] {
            assert!(
                crate::Cli::try_parse_from(base.into_iter().chain(["--audio-highpass", bad]))
                    .is_err(),
                "expected error for stitch --audio-highpass {bad}"
            );
            assert!(
                crate::Cli::try_parse_from(proj_base.into_iter().chain(["--audio-highpass", bad]))
                    .is_err(),
                "expected error for project stitch --audio-highpass {bad}"
            );
        }

        // Valid flags on `reco project stitch`.
        let parsed = crate::Cli::try_parse_from(proj_base.into_iter().chain([
            "--audio-cleanup",
            "--audio-highpass",
            "120",
            "--audio-level",
        ]))
        .unwrap();
        let crate::Commands::Project(proj) = parsed.command else {
            panic!("project");
        };
        let crate::project::ProjectCommand::Stitch(st) = proj.command else {
            panic!("project stitch");
        };
        assert_eq!(
            resolve_audio_cleanup(st.audio_cleanup, st.audio_highpass, st.audio_level),
            AudioCleanupConfig {
                highpass_hz: Some(120.0),
                leveler: true,
            }
        );
    }

    #[test]
    fn rtsp_controls_require_explicit_clock_mapping_and_no_file_window() {
        let base = [
            "reco",
            "stitch",
            "rtsp://127.0.0.1/left",
            "rtsp://127.0.0.1/right",
            "-c",
            "cal.json",
        ];
        assert!(crate::Cli::try_parse_from(base.into_iter().chain(["--rtsp-fps", "30"])).is_err());
        assert!(
            crate::Cli::try_parse_from(base.into_iter().chain(["--rtsp-offsets-us", "0,0"]))
                .is_err()
        );
        let complete = ["--rtsp-fps", "30000/1001", "--rtsp-offsets-us=0,-7000000"];
        let parsed = crate::Cli::try_parse_from(base.into_iter().chain(complete)).unwrap();
        let crate::Commands::Stitch { live_input, .. } = parsed.command else {
            panic!("stitch")
        };
        assert_eq!(live_input.rtsp_fps, Some((30000, 1001)));
        assert_eq!(live_input.rtsp_offsets_us, [0, -7_000_000]);
        for option in ["--start-time", "--end-time", "--sync-offset"] {
            assert!(
                crate::Cli::try_parse_from(base.into_iter().chain(complete).chain([option, "0"]))
                    .is_err(),
                "{option}"
            );
        }
        assert!(
            crate::Cli::try_parse_from(base.into_iter().chain([
                "--rtsp-fps",
                "0/1",
                "--rtsp-offsets-us=0,0"
            ]))
            .is_err()
        );
    }

    #[test]
    fn input_layout_parses_and_resolves_stacked_source_specs() {
        assert_eq!(parse_input_layout("vstack").unwrap(), InputLayout::VStack);
        assert_eq!(parse_input_layout("HSTACK").unwrap(), InputLayout::HStack);
        assert_eq!(
            parse_input_layout("2x2").unwrap(),
            InputLayout::Grid { rows: 2, cols: 2 }
        );
        for bad in ["", "0x2", "2x0", "grid", "2x", "x2"] {
            assert!(parse_input_layout(bad).is_err(), "{bad}");
        }

        assert_eq!(InputLayout::VStack.resolve_grid(2).unwrap(), (2, 1));
        assert_eq!(InputLayout::HStack.resolve_grid(2).unwrap(), (1, 2));
        assert_eq!(
            InputLayout::Grid { rows: 2, cols: 2 }
                .resolve_grid(3)
                .unwrap(),
            (2, 2)
        );
        assert!(
            InputLayout::Grid { rows: 1, cols: 1 }
                .resolve_grid(2)
                .is_err()
        );

        let inputs = vec!["packed.mkv".to_string()];
        let spec = build_file_or_stacked_spec(&inputs, Some(InputLayout::VStack), 2).unwrap();
        assert_eq!(spec.camera_count(), 2);
        assert!(spec.is_file());

        // Reject multiple files, chained segments, and RTSP with --input-layout.
        let two = vec!["a.mp4".to_string(), "b.mp4".to_string()];
        assert!(build_file_or_stacked_spec(&two, Some(InputLayout::VStack), 2).is_err());
        let chained = vec!["a.mp4;b.mp4".to_string()];
        assert!(build_file_or_stacked_spec(&chained, Some(InputLayout::VStack), 2).is_err());
        let rtsp = vec!["rtsp://127.0.0.1/live".to_string()];
        assert!(build_file_or_stacked_spec(&rtsp, Some(InputLayout::VStack), 2).is_err());

        // CLI rejects --input-layout combined with --sync-offset.
        let parsed = crate::Cli::try_parse_from([
            "reco",
            "stitch",
            "packed.mkv",
            "-c",
            "cal.json",
            "--input-layout",
            "vstack",
        ])
        .unwrap();
        let crate::Commands::Stitch { input_layout, .. } = parsed.command else {
            panic!("stitch");
        };
        assert_eq!(input_layout, Some(InputLayout::VStack));
        assert!(
            crate::Cli::try_parse_from([
                "reco",
                "stitch",
                "packed.mkv",
                "-c",
                "cal.json",
                "--input-layout",
                "vstack",
                "--sync-offset",
                "0",
            ])
            .is_err()
        );
    }
}
