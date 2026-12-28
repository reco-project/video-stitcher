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

#[cfg(feature = "profiling")]
fn file_localhost_url(path: &std::path::Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    if raw.starts_with('/') {
        format!("file://localhost{raw}")
    } else {
        format!("file://localhost/{raw}")
    }
}

#[cfg(feature = "profiling")]
#[test]
fn trace_path_collisions_handle_file_urls_literal_file_prefix_and_symlink_parents() {
    let dir = std::env::temp_dir().join(format!(
        "reco-cli-trace-url-collisions-{}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).unwrap();

    let cal = dir.join("match.json");
    let seg_localhost = dir.join("localhost.mp4");
    let seg_upper = dir.join("upper.mp4");
    let out = dir.join("out.mp4");
    std::fs::write(&cal, b"sentinel cal").unwrap();
    std::fs::write(&seg_localhost, b"sentinel localhost").unwrap();
    std::fs::write(&seg_upper, b"sentinel upper").unwrap();

    let localhost_url = file_localhost_url(&seg_localhost);
    let upper_url = format!("FILE:{}", seg_upper.display());
    let out_upper_url = format!("FILE:{}", out.display());
    let chained = format!("{localhost_url};{upper_url}");

    // `file://localhost/...` and uppercase `FILE:...` inputs and outputs are protected.
    for (label, trace_dest, output_arg) in [
        (
            "file://localhost input",
            seg_localhost.as_path(),
            out.to_str().unwrap(),
        ),
        (
            "uppercase FILE: input",
            seg_upper.as_path(),
            out.to_str().unwrap(),
        ),
        (
            "uppercase FILE: output",
            out.as_path(),
            out_upper_url.as_str(),
        ),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", trace_dest)
            .arg("stitch")
            .arg(&chained)
            .arg("-c")
            .arg(&cal)
            .arg("-o")
            .arg(output_arg)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{label}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("must be distinct"),
            "{label}: expected collision error, got: {stderr}"
        );
    }

    // Partially invalid input lists still protect valid `file://localhost/...` segments.
    let partial_invalid = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
        .current_dir(&dir)
        .env("RECO_TRACE_PATH", &seg_localhost)
        .arg("stitch")
        .arg(&localhost_url)
        .arg("http://unsupported.invalid/stream")
        .arg("-c")
        .arg(&cal)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap();
    assert_eq!(
        partial_invalid.status.code(),
        Some(1),
        "{partial_invalid:?}"
    );
    assert!(
        String::from_utf8_lossy(&partial_invalid.stderr).contains("must be distinct"),
        "{partial_invalid:?}"
    );

    assert_eq!(
        std::fs::read(&seg_localhost).unwrap(),
        b"sentinel localhost"
    );
    assert_eq!(std::fs::read(&seg_upper).unwrap(), b"sentinel upper");
    assert!(!out.exists());

    // Literal filesystem arguments starting with `file:` must not have `file:` stripped.
    #[cfg(unix)]
    {
        let literal_cal = dir.join("file:match.json");
        std::fs::write(&literal_cal, b"sentinel literal file colon").unwrap();
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", "file:match.json")
            .arg("stitch")
            .arg(&seg_localhost)
            .arg("-c")
            .arg("file:match.json")
            .arg("-o")
            .arg(&out)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
            "{output:?}"
        );
        assert_eq!(
            std::fs::read(&literal_cal).unwrap(),
            b"sentinel literal file colon",
            "literal file:match.json must remain intact"
        );

        // Symlinked parent folded with `..` resolves to the symlink target's parent.
        let real_dir = dir.join("real_dir");
        let real_sub = real_dir.join("sub");
        std::fs::create_dir_all(&real_sub).unwrap();
        let alias = dir.join("alias");
        std::os::unix::fs::symlink(&real_sub, &alias).unwrap();
        let real_out = real_dir.join("out.mp4");
        let alias_out = alias.join("../out.mp4");
        let sym_output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", &alias_out)
            .arg("stitch")
            .arg(&seg_localhost)
            .arg("-c")
            .arg(&cal)
            .arg("-o")
            .arg(&real_out)
            .output()
            .unwrap();
        assert_eq!(sym_output.status.code(), Some(1), "{sym_output:?}");
        assert!(
            String::from_utf8_lossy(&sym_output.stderr).contains("must be distinct"),
            "{sym_output:?}"
        );
        assert!(!real_out.exists());
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "profiling")]
#[test]
fn trace_path_collisions_protect_derived_cli_outputs() {
    let dir = std::env::temp_dir().join(format!(
        "reco-cli-trace-derived-outputs-{}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).unwrap();

    let left = dir.join("left.mp4");
    let right = dir.join("right.mp4");
    let cal = dir.join("match.json");
    let review = dir.join("match.json.review.json");
    let atomic_cal_tmp = dir.join(".match.json.99999.0.tmp");
    let adjusted = dir.join("calibration_adjusted.json");
    let atomic_adj_tmp = dir.join(".calibration_adjusted.json.99999.0.tmp");
    std::fs::write(&left, b"sentinel left").unwrap();
    std::fs::write(&right, b"sentinel right").unwrap();
    std::fs::write(&cal, b"sentinel cal").unwrap();
    std::fs::write(&review, b"sentinel review").unwrap();
    std::fs::write(&atomic_cal_tmp, b"sentinel atomic cal tmp").unwrap();
    std::fs::write(&adjusted, b"sentinel adjusted").unwrap();
    std::fs::write(&atomic_adj_tmp, b"sentinel atomic adj tmp").unwrap();

    // `reco calibrate`: review report, atomic sibling temp, and FFmpeg URL media inputs.
    let left_url = file_localhost_url(&left);
    let right_url = format!("FILE:{}", right.display());
    for (label, trace_dest) in [
        ("calibrate review report", review.as_path()),
        ("calibrate atomic temp sibling", atomic_cal_tmp.as_path()),
        ("calibrate file://localhost left", left.as_path()),
        ("calibrate FILE: right", right.as_path()),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", trace_dest)
            .args(["calibrate", &left_url, &right_url, "-o", "match.json"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{label}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
            "{label}: {output:?}"
        );
    }

    // `reco preview`: `calibration_adjusted.json` and its atomic temp sibling.
    for (label, trace_dest) in [
        ("preview adjusted calibration", adjusted.as_path()),
        ("preview adjusted atomic temp", atomic_adj_tmp.as_path()),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", trace_dest)
            .arg("preview")
            .arg(&left)
            .arg("-c")
            .arg(&cal)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{label}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
            "{label}: {output:?}"
        );
    }

    // `reco camera`: snapshot directory, snapshot files, and live-calibrate review report.
    #[cfg(feature = "gstreamer")]
    {
        let snap_dir = dir.join("snaps");
        std::fs::create_dir(&snap_dir).unwrap();
        let snap_file = snap_dir.join("snapshot.jpg");
        let snap_tmp = snap_dir.join(".snapshot.jpg.tmp");
        let snap_nested = snap_dir.join("trace.json");
        std::fs::write(&snap_file, b"sentinel snap").unwrap();
        std::fs::write(&snap_tmp, b"sentinel snap tmp").unwrap();

        for (label, trace_dest) in [
            ("camera snapshot.jpg", snap_file.as_path()),
            ("camera .snapshot.jpg.tmp", snap_tmp.as_path()),
            ("camera trace inside snapshot_dir", snap_nested.as_path()),
        ] {
            let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
                .current_dir(&dir)
                .env("RECO_TRACE_PATH", trace_dest)
                .args([
                    "camera",
                    "--left-device",
                    "0",
                    "--right-device",
                    "1",
                    "-c",
                    "match.json",
                    "-o",
                    "out.mp4",
                    "--snapshot-dir",
                    "snaps",
                ])
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(1), "{label}: {output:?}");
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
                "{label}: {output:?}"
            );
        }

        let live_cal_review = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", &review)
            .args([
                "camera",
                "--left-device",
                "0",
                "--right-device",
                "1",
                "-c",
                "match.json",
                "-o",
                "out.mp4",
                "--live-calibrate",
            ])
            .output()
            .unwrap();
        assert_eq!(
            live_cal_review.status.code(),
            Some(1),
            "{live_cal_review:?}"
        );
        assert!(
            String::from_utf8_lossy(&live_cal_review.stderr).contains("must be distinct"),
            "{live_cal_review:?}"
        );
        assert_eq!(std::fs::read(&snap_file).unwrap(), b"sentinel snap");
        assert_eq!(std::fs::read(&snap_tmp).unwrap(), b"sentinel snap tmp");
        assert!(!snap_nested.exists());
    }

    assert_eq!(std::fs::read(&left).unwrap(), b"sentinel left");
    assert_eq!(std::fs::read(&right).unwrap(), b"sentinel right");
    assert_eq!(std::fs::read(&cal).unwrap(), b"sentinel cal");
    assert_eq!(std::fs::read(&review).unwrap(), b"sentinel review");
    assert_eq!(
        std::fs::read(&atomic_cal_tmp).unwrap(),
        b"sentinel atomic cal tmp"
    );
    assert_eq!(std::fs::read(&adjusted).unwrap(), b"sentinel adjusted");
    assert_eq!(
        std::fs::read(&atomic_adj_tmp).unwrap(),
        b"sentinel atomic adj tmp"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "profiling")]
#[test]
fn trace_path_collisions_handle_utf8_nested_file_prefixes_trailing_space_and_models() {
    let dir =
        std::env::temp_dir().join(format!("reco-cli-trace-utf8-models-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();

    let cal = dir.join("match.json");
    let utf8_out = dir.join("match_é.mp4");
    let utf8_in = dir.join("équipe.mp4");
    let nested_clip = dir.join("clip.mp4");
    let right = dir.join("right.mp4");
    let model_dir = dir.join("models").join("yolo");
    std::fs::create_dir_all(&model_dir).unwrap();
    let model_bin = model_dir.join("model.ncnn.bin");
    let engine_labels = dir.join("foo.labels");

    std::fs::write(&cal, b"sentinel cal").unwrap();
    std::fs::write(&utf8_in, b"sentinel utf8 in").unwrap();
    std::fs::write(&nested_clip, b"sentinel nested clip").unwrap();
    std::fs::write(&right, b"sentinel right").unwrap();
    std::fs::write(&model_bin, b"sentinel ncnn bin").unwrap();
    std::fs::write(&engine_labels, b"sentinel trt labels").unwrap();

    // Multibyte UTF-8 output and `file:///` input must never panic and must reject collisions.
    let utf8_raw = utf8_in.to_string_lossy().replace('\\', "/");
    let utf8_url = if utf8_raw.starts_with('/') {
        format!("file://{utf8_raw}")
    } else {
        format!("file:///{utf8_raw}")
    };
    let utf8_non_colliding = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
        .current_dir(&dir)
        .env("RECO_TRACE_PATH", dir.join("ok-trace.json"))
        .args([
            "stitch",
            "file:///capture/équipe.mp4",
            "-c",
            "match.json",
            "-o",
            "match_é.mp4",
        ])
        .output()
        .unwrap();
    assert_ne!(
        utf8_non_colliding.status.code(),
        Some(101),
        "UTF-8 paths must not panic: {utf8_non_colliding:?}"
    );
    assert!(
        !String::from_utf8_lossy(&utf8_non_colliding.stderr).contains("panicked"),
        "{utf8_non_colliding:?}"
    );

    for (label, trace_dest) in [
        ("UTF-8 file:/// input", utf8_in.as_path()),
        ("UTF-8 output", utf8_out.as_path()),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", trace_dest)
            .arg("stitch")
            .arg(&utf8_url)
            .args(["-c", "match.json", "-o", "match_é.mp4"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{label}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
            "{label}: {output:?}"
        );
    }
    assert_eq!(std::fs::read(&utf8_in).unwrap(), b"sentinel utf8 in");
    assert!(!utf8_out.exists());

    // Iterative `file:file:` prefix stripping after `SourceSpec::parse_inputs`.
    let nested_output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
        .current_dir(&dir)
        .env("RECO_TRACE_PATH", &nested_clip)
        .args([
            "stitch",
            "file:file:clip.mp4",
            "-c",
            "match.json",
            "-o",
            "out.mp4",
        ])
        .output()
        .unwrap();
    assert_eq!(nested_output.status.code(), Some(1), "{nested_output:?}");
    assert!(
        String::from_utf8_lossy(&nested_output.stderr).contains("must be distinct"),
        "{nested_output:?}"
    );
    assert_eq!(
        std::fs::read(&nested_clip).unwrap(),
        b"sentinel nested clip"
    );

    // Direct FFmpeg arguments preserve trailing spaces (`calibrate 'file:clip.mp4 '`).
    #[cfg(unix)]
    {
        let trailing_space = dir.join("clip.mp4 ");
        std::fs::write(&trailing_space, b"sentinel trailing space").unwrap();
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", "clip.mp4 ")
            .args(["calibrate", "file:clip.mp4 ", "right.mp4", "-o", "out.json"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
            "{output:?}"
        );
        assert_eq!(
            std::fs::read(&trailing_space).unwrap(),
            b"sentinel trailing space"
        );
    }

    // `--model` bundle directory (`models/yolo/model.ncnn.bin`) and `.labels` sidecar (`foo.labels`).
    for (label, model_arg, trace_dest) in [
        (
            "stitch ncnn model bundle",
            "models/yolo",
            model_bin.as_path(),
        ),
        (
            "stitch trt labels sidecar",
            "foo.engine",
            engine_labels.as_path(),
        ),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", trace_dest)
            .args([
                "stitch",
                "clip.mp4",
                "-c",
                "match.json",
                "-o",
                "out.mp4",
                "--model",
                model_arg,
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{label}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
            "{label}: {output:?}"
        );
    }

    #[cfg(feature = "gstreamer")]
    for (label, model_arg, trace_dest) in [
        (
            "camera ncnn model bundle",
            "models/yolo",
            model_bin.as_path(),
        ),
        (
            "camera trt labels sidecar",
            "foo.engine",
            engine_labels.as_path(),
        ),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", trace_dest)
            .args([
                "camera",
                "--left-device",
                "0",
                "--right-device",
                "1",
                "-c",
                "match.json",
                "-o",
                "out.mp4",
                "--model",
                model_arg,
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{label}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
            "{label}: {output:?}"
        );
    }

    assert_eq!(std::fs::read(&model_bin).unwrap(), b"sentinel ncnn bin");
    assert_eq!(
        std::fs::read(&engine_labels).unwrap(),
        b"sentinel trt labels"
    );

    // Compound FFmpeg `concat:` inputs protect every `|`-delimited member.
    let concat_left1 = dir.join("left1.ts");
    let concat_left2 = dir.join("left2.ts");
    std::fs::write(&concat_left1, b"sentinel concat 1").unwrap();
    std::fs::write(&concat_left2, b"sentinel concat 2").unwrap();
    for (label, trace_dest) in [
        ("concat member 1", concat_left1.as_path()),
        ("concat member 2", concat_left2.as_path()),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&dir)
            .env("RECO_TRACE_PATH", trace_dest)
            .args([
                "calibrate",
                "concat:left1.ts|left2.ts",
                "right.mp4",
                "-o",
                "out.json",
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{label}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("must be distinct"),
            "{label}: {output:?}"
        );
    }
    assert_eq!(std::fs::read(&concat_left1).unwrap(), b"sentinel concat 1");
    assert_eq!(std::fs::read(&concat_left2).unwrap(), b"sentinel concat 2");

    // Network URLs with `;` parameters or `..` must not false-collide with local paths or
    // leak embedded credentials in stderr.
    let crates_trace = dir.join("crates");
    let rtsp_semi = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
        .current_dir(&dir)
        .env("RECO_TRACE_PATH", &crates_trace)
        .args([
            "stitch",
            "rtsp://camera.invalid/live;crates",
            "-c",
            "match.json",
            "-o",
            "out.mp4",
        ])
        .output()
        .unwrap();
    let rtsp_semi_stderr = String::from_utf8_lossy(&rtsp_semi.stderr);
    assert!(
        !rtsp_semi_stderr.contains("must be distinct"),
        "RTSP `;` parameter must not false-collide as local file: {rtsp_semi_stderr}"
    );
    assert!(
        crates_trace.exists(),
        "trace file should be created when no local collision exists"
    );
    std::fs::remove_file(&crates_trace).unwrap();

    let rtsp_creds = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
        .current_dir(&dir)
        .env("RECO_TRACE_PATH", &crates_trace)
        .args([
            "calibrate",
            "rtsp://user:secret@camera.invalid/../../crates",
            "right.mp4",
            "--left-profile",
            "missing-lens.json",
            "-o",
            "out.json",
        ])
        .output()
        .unwrap();
    let rtsp_creds_stderr = String::from_utf8_lossy(&rtsp_creds.stderr);
    assert!(
        !rtsp_creds_stderr.contains("must be distinct"),
        "RTSP URL with `..` must not false-collide as local file: {rtsp_creds_stderr}"
    );
    assert!(
        !rtsp_creds_stderr.contains("user:secret"),
        "RTSP credentials must not leak in stderr: {rtsp_creds_stderr}"
    );
    assert!(
        crates_trace.exists(),
        "trace file should be created when RTSP input has no local collision"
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
    let input = std::path::absolute(std::env::var_os("RECO_PLAYBACK_TEST_VIDEO").unwrap()).unwrap();
    let missing = directory.join("missing.mp4");
    for (right, diagnostic) in [
        (missing, "Open preview inputs"),
        (
            input.clone(),
            "No video frames available at the requested sync offset",
        ),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_reco"))
            .current_dir(&directory)
            .env_remove("RECO_TRACE_PATH")
            .arg("preview")
            .arg(&input)
            .arg(right)
            .arg("-c")
            .arg(&calibration)
            .args([
                "--width",
                "96",
                "--height",
                "64",
                "--sync-offset-ms",
                "3600000",
            ])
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
