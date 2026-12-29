use std::path::PathBuf;

const WINDOWS_GPU_PREFERENCE_DEF: &str = "\
EXPORTS
    NvOptimusEnablement DATA
    AmdPowerXpressRequestHighPerformance DATA
";

fn emit_windows_gpu_preference_exports(bin_name: &str) {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    match target_env.as_str() {
        "msvc" => {
            println!("cargo:rustc-link-arg-bin={bin_name}=/EXPORT:NvOptimusEnablement,DATA");
            println!(
                "cargo:rustc-link-arg-bin={bin_name}=/EXPORT:AmdPowerXpressRequestHighPerformance,DATA"
            );
        }
        "gnu" => {
            if let Some(out_dir) = std::env::var_os("OUT_DIR").map(PathBuf::from) {
                let def_path = out_dir.join("gpu_preference.def");
                let needs_write = std::fs::read_to_string(&def_path).ok().as_deref()
                    != Some(WINDOWS_GPU_PREFERENCE_DEF);
                if needs_write {
                    std::fs::write(&def_path, WINDOWS_GPU_PREFERENCE_DEF)
                        .expect("failed to write Windows GPU preference .def file");
                }
                println!("cargo:rustc-link-arg-bin={bin_name}={}", def_path.display());
            }
        }
        _ => {}
    }
}

fn emit_macos_coreai_swift_rpath() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" && std::env::var_os("CARGO_FEATURE_COREAI").is_some() {
        // Resolve `@rpath/libswift_Concurrency.dylib` when rustc links with its default
        // macOS 11.0 deployment target (< 12.0).
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
    }
}

fn main() {
    // Export Windows hybrid-GPU preference symbols in the PE export table of `reco.exe`.
    emit_windows_gpu_preference_exports("reco");
    emit_macos_coreai_swift_rpath();
    println!("cargo:rerun-if-changed=build.rs");
}
