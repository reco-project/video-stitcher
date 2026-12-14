//! Command-line parsing must not create or truncate profiling output.

#[test]
fn argument_only_exits_leave_trace_untouched() {
    let directory = std::env::temp_dir().join(format!("reco-cli-startup-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let trace = directory.join("reco-trace.json");
    for arguments in [
        vec!["--help"],
        vec!["--version"],
        vec!["stitch", "--help"],
        vec!["--invalid-argument-for-test"],
    ] {
        for existing in [false, true] {
            if existing {
                std::fs::write(&trace, "previous trace").unwrap();
            }
            let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
                .args(&arguments)
                .current_dir(&directory)
                .env_remove("RECO_TRACE_PATH")
                .output()
                .unwrap();
            assert_eq!(
                output.status.success(),
                arguments[0] != "--invalid-argument-for-test",
                "{output:?}"
            );
            if existing {
                assert_eq!(std::fs::read_to_string(&trace).unwrap(), "previous trace");
                std::fs::remove_file(&trace).unwrap();
            } else {
                assert!(!trace.exists(), "{arguments:?} created a trace");
            }
        }
    }
    std::fs::remove_dir(directory).unwrap();
}

#[cfg(feature = "profiling")]
#[test]
fn info_skips_trace_creation() {
    let directory =
        std::env::temp_dir().join(format!("reco-cli-info-trace-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let trace = directory.join("reco-trace.json");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
        .args(["info", "--json"])
        .current_dir(&directory)
        .env_remove("RECO_TRACE_PATH")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let _: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(!trace.exists(), "reco info must not create reco-trace.json");
    std::fs::remove_dir(directory).unwrap();
}

#[cfg(feature = "profiling")]
#[test]
fn unusable_trace_path_is_a_command_error_not_a_panic() {
    let directory =
        std::env::temp_dir().join(format!("reco-cli-trace-error-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let trace = directory.join("reco-trace.json");
    std::fs::create_dir(&trace).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
        .args([
            "stitch",
            "missing.mp4",
            "-c",
            "missing.json",
            "-o",
            "out.mp4",
        ])
        .current_dir(&directory)
        .env_remove("RECO_TRACE_PATH")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("create profiling trace reco-trace.json"),
        "{error}"
    );
    assert!(!error.contains("panicked"), "{error}");

    let custom_dir = directory.join("custom-dir");
    std::fs::create_dir(&custom_dir).unwrap();
    let custom_output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
        .args([
            "stitch",
            "missing.mp4",
            "-c",
            "missing.json",
            "-o",
            "out.mp4",
        ])
        .current_dir(&directory)
        .env("RECO_TRACE_PATH", &custom_dir)
        .output()
        .unwrap();
    assert_eq!(custom_output.status.code(), Some(1), "{custom_output:?}");
    let custom_error = String::from_utf8_lossy(&custom_output.stderr);
    assert!(
        custom_error.contains(&format!("create profiling trace {}", custom_dir.display())),
        "{custom_error}"
    );
    assert!(!custom_error.contains("panicked"), "{custom_error}");

    std::fs::remove_dir(custom_dir).unwrap();
    std::fs::remove_dir(trace).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[cfg(feature = "profiling")]
#[test]
fn trace_path_collisions_leave_inputs_and_outputs_intact() {
    let dir =
        std::env::temp_dir().join(format!("reco-cli-trace-collisions-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();

    let cal = dir.join("match.json");
    let seg1 = dir.join("left1.mp4");
    let seg2 = dir.join("left2.mp4");
    let hard_cal = dir.join("hard-match.json");
    let default_named_cal = dir.join("reco-trace.json");
    std::fs::write(&cal, b"sentinel calibration").unwrap();
    std::fs::write(&seg1, b"sentinel segment 1").unwrap();
    std::fs::write(&seg2, b"sentinel segment 2").unwrap();
    std::fs::hard_link(&cal, &hard_cal).unwrap();
    std::fs::write(&default_named_cal, b"sentinel default trace name").unwrap();

    let chained = format!("{};file:{}", seg1.display(), seg2.display());
    let out = dir.join("out.mp4");

    let mut cases: Vec<(&str, std::path::PathBuf)> = vec![
        ("calibration", cal.clone()),
        ("hardlink calibration", hard_cal.clone()),
        ("first input segment", seg1.clone()),
        ("second file: input segment", seg2.clone()),
        ("output destination", out.clone()),
    ];
    #[cfg(unix)]
    {
        let sym_cal = dir.join("sym-match.json");
        std::os::unix::fs::symlink(&cal, &sym_cal).unwrap();
        cases.push(("symlink calibration", sym_cal));
    }

    for (label, trace_dest) in cases {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", &trace_dest)
            .arg("stitch")
            .arg(&chained)
            .arg("-c")
            .arg(&cal)
            .arg("-o")
            .arg(&out)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{label}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("must be distinct"),
            "{label}: expected collision error, got: {stderr}"
        );
        assert_eq!(
            std::fs::read(&cal).unwrap(),
            b"sentinel calibration",
            "{label}: calibration truncated"
        );
        assert_eq!(
            std::fs::read(&seg1).unwrap(),
            b"sentinel segment 1",
            "{label}: seg1 truncated"
        );
        assert_eq!(
            std::fs::read(&seg2).unwrap(),
            b"sentinel segment 2",
            "{label}: seg2 truncated"
        );
        assert!(!out.exists(), "{label}: out.mp4 created");
    }

    // Default `reco-trace.json` colliding with `-c reco-trace.json` also leaves file intact.
    let default_collision = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
        .current_dir(&dir)
        .env_remove("RECO_TRACE_PATH")
        .arg("stitch")
        .arg(&seg1)
        .arg("-c")
        .arg("reco-trace.json")
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    assert_eq!(
        default_collision.status.code(),
        Some(1),
        "{default_collision:?}"
    );
    assert!(
        String::from_utf8_lossy(&default_collision.stderr).contains("must be distinct"),
        "{default_collision:?}"
    );
    assert_eq!(
        std::fs::read(&default_named_cal).unwrap(),
        b"sentinel default trace name"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn export_collisions_leave_inputs_intact() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::projection::Cylinder;

    let dir = std::env::temp_dir().join(format!("reco-cli-export-paths-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let calibration = dir.join("calibration.json");
    Calibration::new(
        vec![Lens::flat(64, 36)],
        Cylinder::default(),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    )
    .to_file(&calibration)
    .unwrap();
    let bytes = std::fs::read(&calibration).unwrap();
    let input = dir.join("input.mp4");
    std::fs::write(&input, b"preserve recording").unwrap();
    let url = format!("file:{}", input.display());
    for (source, events) in [
        (input.as_path(), &calibration),
        (std::path::Path::new(&url), &input),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env_remove("RECO_TRACE_PATH")
            .arg("stitch")
            .arg(source)
            .arg("-c")
            .arg(&calibration)
            .args(["-o", "out.mp4", "--cpu", "--events"])
            .arg(events)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
            "{output:?}"
        );
        assert_eq!(std::fs::read(&calibration).unwrap(), bytes);
        assert_eq!(std::fs::read(&input).unwrap(), b"preserve recording");
        assert!(!dir.join("out.mp4").exists());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires a display, a GPU, and RECO_PLAYBACK_TEST_VIDEO pointing to a short video"]
fn preview_startup_reports_open_and_first_frame_failures() {
    use reco_core::calibration::{Calibration, Framing, Lens};
    use reco_core::projection::CameraRig;

    let directory = std::env::temp_dir().join(format!("reco-cli-preview-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let calibration = directory.join("calibration.json");
    Calibration::new(
        vec![Lens::fisheye(128, 96, 64.0, 64.0, 64.0, 48.0, [0.0; 4]); 2],
        CameraRig::dual_yaw(60.0_f64.to_radians(), 0.05),
        Framing {
            yaw: 0.0,
            tilt: 0.0,
            roll: 0.0,
        },
    )
    .to_file(&calibration)
    .unwrap();
    let input = std::env::var_os("RECO_PLAYBACK_TEST_VIDEO").unwrap();
    let missing = directory.join("missing.mp4");
    for (right, diagnostic) in [
        (missing.into_os_string(), "Open preview inputs"),
        (
            input.clone(),
            "No video frames available at the requested sync offset",
        ),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .env_remove("RECO_TRACE_PATH")
            .arg("preview")
            .arg(&input)
            .arg(right)
            .arg("-c")
            .arg(&calibration)
            .args(["--width", "96", "--height", "64", "--sync-offset", "100000"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(diagnostic), "{error}");
        assert!(!error.contains("panic"), "{error}");
        assert!(
            !error.contains("cuCtx") && !error.contains("cuMem"),
            "{error}"
        );
    }
    std::fs::remove_dir_all(directory).unwrap();
}
