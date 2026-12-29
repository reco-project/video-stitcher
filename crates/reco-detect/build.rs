fn main() {
    // Only compile the TensorRT C++ wrapper and link native libraries
    // when the `tensorrt-native` feature is enabled. On systems without
    // TensorRT (CI runners, desktops without NVIDIA GPU), the feature is
    // off and this build script is a no-op.
    if std::env::var("CARGO_FEATURE_TENSORRT_NATIVE").is_ok() {
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .file("csrc/tensorrt_wrapper.cpp")
            .include("csrc")
            .flag("-std=c++14")
            .flag("-w"); // Suppress deprecation warnings from NVIDIA headers

        // CUDA include paths (check standard locations)
        let cuda_include_paths = [
            "/opt/cuda/include",       // Arch Linux
            "/usr/local/cuda/include", // Ubuntu / Jetson
            "/usr/include",            // System-wide
        ];
        for path in &cuda_include_paths {
            if std::path::Path::new(path)
                .join("cuda_runtime_api.h")
                .exists()
            {
                build.include(path);
                break;
            }
        }

        // Allow override via CUDA_HOME
        if let Ok(cuda_home) = std::env::var("CUDA_HOME") {
            build.include(format!("{cuda_home}/include"));
        }

        build.compile("tensorrt_wrapper");

        println!("cargo:rustc-link-lib=nvinfer");
        println!("cargo:rustc-link-lib=cudart");

        // Standard library search paths (Jetson + desktop)
        println!("cargo:rustc-link-search=/usr/lib/aarch64-linux-gnu");
        println!("cargo:rustc-link-search=/usr/lib/x86_64-linux-gnu");
        println!("cargo:rustc-link-search=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-search=/opt/cuda/lib64");

        // Allow override via environment variables
        if let Ok(trt_lib) = std::env::var("TENSORRT_LIB_DIR") {
            println!("cargo:rustc-link-search={trt_lib}");
        }
        if let Ok(cuda_lib) = std::env::var("CUDA_LIB_DIR") {
            println!("cargo:rustc-link-search={cuda_lib}");
        }
    }

    // NCNN: link to a pre-built ncnn static library.
    // Build ncnn from source with: cmake .. -DNCNN_ARM82=OFF && make
    // Set NCNN_DIR to the install prefix (contains lib/ and include/).
    if std::env::var("CARGO_FEATURE_NCNN").is_ok() {
        let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if let Ok(ncnn_dir) = std::env::var("NCNN_DIR") {
            println!("cargo:rustc-link-search={ncnn_dir}/lib");
        } else {
            println!("cargo:rustc-link-search=/usr/local/lib");
            println!("cargo:rustc-link-search=/usr/lib");
        }
        println!("cargo:rustc-link-lib=static=ncnn");
        match target_os.as_str() {
            "linux" => {
                println!("cargo:rustc-link-lib=stdc++");
                println!("cargo:rustc-link-lib=gomp");
            }
            "macos" | "ios" => {
                println!("cargo:rustc-link-lib=c++");
            }
            _ => {}
        }
    }

    if std::env::var("CARGO_FEATURE_COREAI").is_ok() {
        let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "macos" || target_os == "ios" {
            compile_coreai_swift_bridge(&target_os);
        }
    }

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && std::env::var_os("CARGO_FEATURE_ORT").is_some()
        && std::env::var_os("CARGO_FEATURE_LOAD_DYNAMIC").is_none()
    {
        link_macos_clang_rt();
    }

    println!("cargo:rerun-if-changed=csrc/tensorrt_wrapper.cpp");
    println!("cargo:rerun-if-changed=csrc/tensorrt_wrapper.h");
    println!("cargo:rerun-if-changed=csrc/coreai_bridge.swift");
    println!("cargo:rerun-if-changed=csrc/coreai_bridge.h");
    println!("cargo:rerun-if-env-changed=TENSORRT_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NCNN_DIR");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=IPHONEOS_DEPLOYMENT_TARGET");
}

fn compile_coreai_swift_bridge(target_os: &str) {
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-env-changed=SDKROOT");

    let manifest_dir = std::path::PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR missing"),
    );
    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR missing"));
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| "aarch64".into());
    let swift_arch = match target_arch.as_str() {
        "aarch64" => "arm64",
        other => other,
    };
    let is_sim = std::env::var("CARGO_CFG_TARGET_ABI").as_deref() == Ok("sim");

    let (sdk_name, swift_target, swift_platform_dir) = if target_os == "ios" {
        let deploy =
            std::env::var("IPHONEOS_DEPLOYMENT_TARGET").unwrap_or_else(|_| "17.0".to_string());
        if is_sim {
            (
                "iphonesimulator",
                format!("{swift_arch}-apple-ios{deploy}-simulator"),
                "iphonesimulator",
            )
        } else {
            (
                "iphoneos",
                format!("{swift_arch}-apple-ios{deploy}"),
                "iphoneos",
            )
        }
    } else {
        let deploy =
            std::env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "14.0".to_string());
        (
            "macosx",
            format!("{swift_arch}-apple-macos{deploy}"),
            "macosx",
        )
    };

    let sdk_output = std::process::Command::new("xcrun")
        .args(["--sdk", sdk_name, "--show-sdk-path"])
        .output()
        .expect("failed to invoke `xcrun --show-sdk-path` for Core AI bridge");
    assert!(
        sdk_output.status.success(),
        "xcrun --sdk {sdk_name} --show-sdk-path failed: {}",
        String::from_utf8_lossy(&sdk_output.stderr)
    );
    let sdk_path = String::from_utf8_lossy(&sdk_output.stdout)
        .trim()
        .to_string();

    let header = manifest_dir.join("csrc/coreai_bridge.h");
    let swift_src = manifest_dir.join("csrc/coreai_bridge.swift");
    let obj_path = out_dir.join("coreai_bridge.o");
    let lib_path = out_dir.join("libcoreai_bridge.a");

    // Compiling with a deployment target below macOS 27 / iOS 27 causes swiftc
    // to emit weak framework autolink load commands (`LC_LINKER_OPTION`) for
    // `CoreAI` when present in the SDK, so binaries launch cleanly on macOS 15-26.
    let status = std::process::Command::new("xcrun")
        .args([
            "swiftc",
            "-emit-object",
            "-parse-as-library",
            "-O",
            "-target",
            &swift_target,
            "-sdk",
            &sdk_path,
            "-import-objc-header",
        ])
        .arg(&header)
        .arg("-o")
        .arg(&obj_path)
        .arg(&swift_src)
        .status()
        .expect("failed to invoke `xcrun swiftc` for Core AI bridge");
    assert!(
        status.success(),
        "swiftc failed compiling csrc/coreai_bridge.swift for {swift_target}"
    );

    let ar_status = std::process::Command::new("xcrun")
        .args(["ar", "rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke `xcrun ar` for Core AI bridge");
    assert!(
        ar_status.success(),
        "ar failed archiving libcoreai_bridge.a"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=coreai_bridge");
    println!("cargo:rustc-link-search=native={sdk_path}/usr/lib/swift");
    println!("cargo:rustc-link-search=native=/usr/lib/swift");
    if target_os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
    }
    if let Ok(dev_out) = std::process::Command::new("xcode-select")
        .arg("-p")
        .output()
        && dev_out.status.success()
    {
        let dev_dir = String::from_utf8_lossy(&dev_out.stdout).trim().to_string();
        if !dev_dir.is_empty() {
            let toolchain_swift = format!(
                "{dev_dir}/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift/{swift_platform_dir}"
            );
            if std::path::Path::new(&toolchain_swift).is_dir() {
                println!("cargo:rustc-link-search=native={toolchain_swift}");
            }
        }
    }
}

fn find_macos_clang_rt() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    let candidates: &[(&str, &[&str])] = &[
        ("xcrun", &["clang", "-print-resource-dir"]),
        ("clang", &["-print-resource-dir"]),
    ];
    for (program, args) in candidates {
        let Ok(output) = std::process::Command::new(program).args(*args).output() else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let dir = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if dir.is_empty() {
            continue;
        }
        let darwin_dir = std::path::PathBuf::from(dir).join("lib").join("darwin");
        let archive = darwin_dir.join("libclang_rt.osx.a");
        if archive.is_file() {
            return Some((darwin_dir, archive));
        }
    }
    None
}

fn link_macos_clang_rt() {
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-env-changed=SDKROOT");
    println!("cargo:rerun-if-env-changed=PATH");

    let Some((darwin_dir, archive)) = find_macos_clang_rt() else {
        return;
    };
    // Prebuilt macOS ONNX Runtime CoreML objects reference `___isPlatformVersionAtLeast`
    // from Apple's compiler-rt archive when linked against Rust's default macOS 11.0
    // deployment target. Emit search + `static:-bundle` (not `rustc-link-arg`) so Cargo
    // propagates it to downstream binaries (`reco-cli`, `reco-gui`) and tests without
    // bundling `libclang_rt.osx.a` into `libreco_detect.rlib`.
    println!("cargo:rerun-if-changed={}", archive.display());
    println!("cargo:rustc-link-search=native={}", darwin_dir.display());
    println!("cargo:rustc-link-lib=static:-bundle=clang_rt.osx");
}
