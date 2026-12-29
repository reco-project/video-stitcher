use std::path::{Path, PathBuf};
use std::process::Command;

fn git_output(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() { None } else { Some(text) }
}

fn git_path(rel: &str) -> Option<PathBuf> {
    git_output(&["rev-parse", "--git-path", rel]).map(PathBuf::from)
}

fn is_workspace_git_repo() -> bool {
    let Some(manifest_dir) = std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from) else {
        return false;
    };
    let Some(workspace_root) = manifest_dir.parent().and_then(Path::parent) else {
        return false;
    };
    let Some(toplevel) = git_output(&["rev-parse", "--show-toplevel"]) else {
        return false;
    };
    match (
        std::fs::canonicalize(workspace_root),
        std::fs::canonicalize(toplevel),
    ) {
        (Ok(ws), Ok(top)) => ws == top,
        _ => false,
    }
}

fn watch_if_exists(path: &Path) -> bool {
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
        true
    } else {
        false
    }
}

fn watch_nearest_existing_ref_parent(ref_path: &Path, refs_dir: &Path) {
    let mut current = ref_path.parent();
    while let Some(dir) = current {
        if !dir.starts_with(refs_dir) {
            break;
        }
        if watch_if_exists(dir) {
            break;
        }
        current = dir.parent();
    }
}

fn emit_git_metadata() {
    if !is_workspace_git_repo() {
        return;
    }

    if let Some(hash) = git_output(&["rev-parse", "--short", "HEAD"]) {
        println!("cargo:rustc-env=GIT_HASH={hash}");
    }

    // Resolve git metadata paths through git itself so linked worktrees
    // (where `.git` is a file rather than a directory), reftable repos, and
    // source archives never emit a missing `rerun-if-changed` path that forces
    // a rebuild on every invocation.
    let worktree_tables = git_path("reftable/tables.list");
    let mut watched_reftable = worktree_tables.as_deref().is_some_and(watch_if_exists);
    if let Some(common_dir) = git_output(&["rev-parse", "--git-common-dir"]).map(PathBuf::from) {
        let common_tables = common_dir.join("reftable/tables.list");
        let same_path = worktree_tables
            .as_deref()
            .and_then(|p| std::fs::canonicalize(p).ok())
            .zip(std::fs::canonicalize(&common_tables).ok())
            .is_some_and(|(a, b)| a == b);
        if !same_path && watch_if_exists(&common_tables) {
            watched_reftable = true;
        }
    }
    if watched_reftable {
        return;
    }

    if let Some(head) = git_path("HEAD")
        && watch_if_exists(&head)
        && let Ok(contents) = std::fs::read_to_string(&head)
        && let Some(ref_name) = contents.trim().strip_prefix("ref: ")
        && let Some(ref_path) = git_path(ref_name)
        && !watch_if_exists(&ref_path)
    {
        if let Some(packed_refs) = git_path("packed-refs") {
            watch_if_exists(&packed_refs);
        }
        if let Some(refs_dir) = git_path("refs") {
            watch_nearest_existing_ref_parent(&ref_path, &refs_dir);
        }
    }
}

const WINDOWS_GPU_PREFERENCE_DEF: &str = "\
EXPORTS
    NvOptimusEnablement DATA
    AmdPowerXpressRequestHighPerformance DATA
";

fn emit_windows_gpu_preference_exports() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    match target_env.as_str() {
        "msvc" => {
            // Export Windows hybrid-GPU preference symbols in the PE export table of `reco-gui.exe`.
            println!("cargo:rustc-link-arg-bin=reco-gui=/EXPORT:NvOptimusEnablement,DATA");
            println!(
                "cargo:rustc-link-arg-bin=reco-gui=/EXPORT:AmdPowerXpressRequestHighPerformance,DATA"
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
                println!("cargo:rustc-link-arg-bin=reco-gui={}", def_path.display());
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
    let config = slint_build::CompilerConfiguration::new().with_style("fluent-dark".to_string());
    slint_build::compile_with_config("ui/main.slint", config).unwrap();

    emit_git_metadata();
    emit_windows_gpu_preference_exports();
    emit_macos_coreai_swift_rpath();
    println!("cargo:rerun-if-changed=build.rs");
}
