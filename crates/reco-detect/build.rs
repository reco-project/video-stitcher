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
        if let Ok(ncnn_dir) = std::env::var("NCNN_DIR") {
            println!("cargo:rustc-link-search={ncnn_dir}/lib");
            println!("cargo:rustc-link-lib=static=ncnn");
            // ncnn depends on C++ standard library
            println!("cargo:rustc-link-lib=stdc++");
            // ncnn uses OpenMP for threading on ARM
            println!("cargo:rustc-link-lib=gomp");
        } else {
            // Try standard system paths
            println!("cargo:rustc-link-lib=static=ncnn");
            println!("cargo:rustc-link-lib=stdc++");
            println!("cargo:rustc-link-lib=gomp");
            println!("cargo:rustc-link-search=/usr/local/lib");
            println!("cargo:rustc-link-search=/usr/lib");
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
    println!("cargo:rerun-if-env-changed=TENSORRT_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NCNN_DIR");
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
