//! Collision and containment checks keeping CLI side outputs (`--benchmark-json`,
//! `RECO_TRACE_PATH`) from overwriting command inputs, model bundles, or primary outputs.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

use anyhow::bail;

/// Command inputs, outputs, directories, and derived targets that a CLI side output must
/// never collide with or overwrite.
#[derive(Clone, Default)]
pub(crate) struct ProtectedPaths {
    /// Exact files (or symlink targets) the output path must not collide with.
    pub(crate) files: Vec<PathBuf>,
    /// O(1) deduplication set mirroring `files`.
    file_set: HashSet<PathBuf>,
    /// Directories the output path must not equal or reside within.
    pub(crate) directories: Vec<PathBuf>,
    /// Targets persisted via `reco_io::calibration_archive::save_with_archive`, whose sibling
    /// atomic temporary files (`.{stem}.{pid}.{seq}.tmp`) are also protected.
    #[cfg(feature = "profiling")]
    pub(crate) atomic_save_targets: Vec<PathBuf>,
}

impl ProtectedPaths {
    fn push_unique_file(&mut self, path: PathBuf) {
        if !path.as_os_str().is_empty() && self.file_set.insert(path.clone()) {
            self.files.push(path);
        }
    }

    /// Protect a literal filesystem path without stripping `file:` prefixes.
    pub(crate) fn push_literal(&mut self, path: impl Into<PathBuf>) {
        self.push_unique_file(path.into());
    }

    /// Protect an FFmpeg-opened file or URL without trimming whitespace, stripping
    /// `file:` / `concat:` / `concatf:` / `subfile:` prefixes and skipping network URIs.
    pub(crate) fn push_ffmpeg_path(&mut self, raw: &str) {
        self.push_ffmpeg_path_inner(raw, 0);
    }

    fn push_ffmpeg_path_inner(&mut self, raw: &str, depth: usize) {
        if raw.is_empty()
            || depth > 8
            || has_non_file_uri_scheme(raw)
            || has_non_file_uri_scheme(raw.trim())
        {
            return;
        }
        self.push_unique_file(PathBuf::from(raw));
        if let Some(rest) = strip_prefix_icase(raw, "concat:") {
            for member in rest.split('|').filter(|m| !m.is_empty()) {
                self.push_ffmpeg_path_inner(member, depth + 1);
            }
        } else if let Some(rest) = ["concatf:", "subfile:"]
            .iter()
            .find_map(|p| strip_prefix_icase(raw, p))
        {
            self.push_ffmpeg_path_inner(rest, depth + 1);
        } else if strip_prefix_icase(raw, "subfile,").is_some()
            && let Some((_, inner)) = raw.split_once(",,:")
        {
            self.push_ffmpeg_path_inner(inner, depth + 1);
        } else if let Some(rest) = strip_prefix_icase(raw, "file:") {
            // Preserve FFmpeg's single-stripped `file:` target (e.g. `file:nested.mp4` for
            // `file:file:nested.mp4`), then strip arbitrary-depth nested `file:` / `file:///`
            // prefixes iteratively so the guard matches `reco_io::output::local_ffmpeg_path`
            // without recording O(k) intermediate `file:file:...` suffixes.
            self.push_unique_file(PathBuf::from(rest));
            let mut cur = rest;
            loop {
                if let Some(local) = rfc8089_local_path(cur) {
                    self.push_unique_file(PathBuf::from(local));
                }
                if let Some(next) = strip_prefix_icase(cur, "file:") {
                    cur = next;
                } else {
                    break;
                }
            }
            self.push_unique_file(reco_io::output::local_ffmpeg_path(Path::new(raw)).to_path_buf());
            self.push_ffmpeg_path_inner(cur, depth + 1);
        }
    }

    fn push_ffmpeg_from_path(&mut self, path: &Path) {
        match path.to_str() {
            Some(raw) => self.push_ffmpeg_path(raw),
            None => self.push_unique_file(path.to_path_buf()),
        }
    }

    /// Protect `SourceSpec`-parsed inputs (`Stitch` and `Preview`) across chained `;` segments.
    pub(crate) fn push_source_inputs(&mut self, inputs: &[String]) {
        if let Ok(spec) = reco_io::SourceSpec::parse_inputs(inputs) {
            for path in spec.file_paths() {
                self.push_ffmpeg_from_path(path);
            }
        }
        for raw in inputs {
            let trimmed_entry = raw.trim();
            if trimmed_entry.is_empty() || has_non_file_uri_scheme(trimmed_entry) {
                continue;
            }
            for raw_seg in raw.split(';') {
                let trimmed = raw_seg.trim();
                if trimmed.is_empty() || has_non_file_uri_scheme(trimmed) {
                    continue;
                }
                if let Ok(file_input) = trimmed.parse::<reco_io::FileInput>() {
                    for path in file_input.segments() {
                        self.push_ffmpeg_from_path(path);
                    }
                }
                self.push_ffmpeg_path(trimmed);
                if raw_seg != trimmed && !has_non_file_uri_scheme(raw_seg) {
                    self.push_ffmpeg_path(raw_seg);
                }
            }
        }
    }

    /// Protect a directory itself and every path resolving inside it.
    pub(crate) fn push_directory(&mut self, dir: impl Into<PathBuf>) {
        let dir = dir.into();
        if !dir.as_os_str().is_empty() && !self.directories.contains(&dir) {
            self.directories.push(dir);
        }
    }

    /// Protect a `--model` file or bundle directory and its sibling `.labels` sidecar.
    pub(crate) fn push_model(&mut self, model: impl Into<PathBuf>) {
        let model = model.into();
        self.push_literal(&model);
        self.push_directory(&model);
        if model.is_dir() {
            self.push_literal(model.join("model.ncnn.param"));
            self.push_literal(model.join("model.ncnn.bin"));
        }
        let labels = model.with_extension("labels");
        if labels != model {
            self.push_literal(labels);
        }
    }

    /// Protect a target saved with `save_with_archive` and its sibling atomic temp files.
    #[cfg(feature = "profiling")]
    pub(crate) fn push_atomic_save_target(&mut self, target: impl Into<PathBuf>) {
        let target = target.into();
        self.push_unique_file(target.clone());
        if !self.atomic_save_targets.contains(&target) {
            self.atomic_save_targets.push(target);
        }
    }
}

fn strip_prefix_icase<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    s.as_bytes()
        .get(..prefix.len())?
        .eq_ignore_ascii_case(prefix.as_bytes())
        .then(|| &s[prefix.len()..])
}

fn strip_win_slash(path: &str) -> &str {
    let b = path.as_bytes();
    if b.len() >= 4
        && b[0] == b'/'
        && b[1].is_ascii_alphabetic()
        && b[2] == b':'
        && matches!(b[3], b'/' | b'\\')
    {
        &path[1..]
    } else {
        path
    }
}

fn rfc8089_local_path(rest: &str) -> Option<String> {
    let after = rest.strip_prefix("//")?;
    let local = if let Some(tail) = strip_prefix_icase(after, "localhost/") {
        (!tail.is_empty()).then(|| strip_win_slash(&format!("/{tail}")).to_string())?
    } else if after.starts_with('/') {
        strip_win_slash(after).to_string()
    } else {
        return None;
    };
    (!local.is_empty() && local != "/").then_some(local)
}

fn extract_uri_scheme(raw: &str) -> Option<&str> {
    let idx = raw.find("://")?;
    let b = raw.as_bytes().get(..idx)?;
    (b.len() >= 2
        && b[0].is_ascii_alphabetic()
        && b[1..]
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.')))
    .then(|| &raw[..idx])
}

fn has_non_file_uri_scheme(raw: &str) -> bool {
    extract_uri_scheme(raw).is_some_and(|s| !s.eq_ignore_ascii_case("file"))
}

/// Format a path for diagnostics while redacting embedded URI credentials.
pub(crate) fn format_path_redacted(path: &Path) -> String {
    let raw = path.to_string_lossy();
    if let Some(scheme) = extract_uri_scheme(&raw) {
        let rest = &raw[scheme.len() + 3..];
        let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        if let Some(at) = rest[..end].rfind('@') {
            return format!("{}://***@{}", &raw[..scheme.len()], &rest[at + 1..]);
        }
    }
    raw.into_owned()
}

/// Resolve a potentially non-existent path step-by-step from root/CWD so existing
/// symlinked parents are canonicalized before any subsequent `..` is folded.
pub(crate) fn resolve_for_collision(path: &Path) -> Option<PathBuf> {
    if path.as_os_str().is_empty() {
        return None;
    }
    let abs = std::path::absolute(path).ok()?;
    let mut resolved = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Prefix(p) => resolved.push(p.as_os_str()),
            Component::RootDir | Component::Normal(_) => {
                resolved.push(comp.as_os_str());
                if let Ok(canon) = std::fs::canonicalize(&resolved) {
                    resolved = canon;
                }
            }
        }
    }
    Some(resolved)
}

#[cfg(any(
    target_os = "windows",
    target_os = "macos",
    all(feature = "profiling", test)
))]
pub(crate) fn fold_path_components(path: &Path) -> Vec<String> {
    path.components()
        .map(|c| c.as_os_str().to_string_lossy().to_lowercase())
        .collect()
}

pub(crate) fn resolved_paths_equal(first: &Path, second: &Path) -> bool {
    if first == second {
        return true;
    }
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        fold_path_components(first) == fold_path_components(second)
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        false
    }
}

pub(crate) fn resolved_path_starts_with(path: &Path, dir: &Path) -> bool {
    if path.starts_with(dir) {
        return true;
    }
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        let (p, d) = (fold_path_components(path), fold_path_components(dir));
        p.len() >= d.len() && p[..d.len()] == d[..]
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        false
    }
}

#[cfg(unix)]
fn is_same_file_nonblocking(first: &Path, second: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    // Compare `(st_dev, st_ino)` via `stat(2)` without `open(2)` so FIFOs never block.
    std::fs::metadata(first)
        .ok()
        .zip(std::fs::metadata(second).ok())
        .is_some_and(|(a, b)| a.dev() == b.dev() && a.ino() == b.ino())
}

#[cfg(not(unix))]
fn is_same_file_nonblocking(first: &Path, second: &Path) -> bool {
    same_file::is_same_file(first, second).unwrap_or(false)
}

#[cfg(all(feature = "profiling", unix))]
pub(crate) fn opened_file_matches_path(file: &std::fs::File, other: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    file.metadata()
        .ok()
        .zip(std::fs::metadata(other).ok())
        .is_some_and(|(a, b)| a.dev() == b.dev() && a.ino() == b.ino())
}

#[cfg(all(feature = "profiling", not(unix)))]
pub(crate) fn opened_file_matches_path(file: &std::fs::File, other: &Path) -> bool {
    let Ok(cloned) = file.try_clone() else {
        return false;
    };
    same_file::Handle::from_file(cloned)
        .ok()
        .zip(same_file::Handle::from_path(other).ok())
        .is_some_and(|(a, b)| a == b)
}

pub(crate) fn paths_collide(first: &Path, second: &Path) -> bool {
    first == second
        || is_same_file_nonblocking(first, second)
        || resolve_for_collision(first)
            .zip(resolve_for_collision(second))
            .is_some_and(|(a, b)| resolved_paths_equal(&a, &b))
}

fn parent_or_dot(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// Whether `path` equals `dir`, resolves inside `dir`, or has its own parent inside `dir`.
pub(crate) fn path_is_inside_dir(path: &Path, dir: &Path) -> bool {
    if paths_collide(path, dir) {
        return true;
    }
    let Some(rdir) = resolve_for_collision(dir) else {
        return false;
    };
    resolve_for_collision(path).is_some_and(|p| resolved_path_starts_with(&p, &rdir))
        || resolve_for_collision(parent_or_dot(path))
            .is_some_and(|p| resolved_path_starts_with(&p, &rdir))
}

#[cfg(feature = "profiling")]
pub(crate) fn collides_with_atomic_temp_sibling(trace: &Path, target: &Path) -> bool {
    let (Some(rt), Some(rp)) = (
        resolve_for_collision(trace),
        resolve_for_collision(parent_or_dot(target)),
    ) else {
        return false;
    };
    if !rt.parent().is_some_and(|p| resolved_paths_equal(p, &rp)) {
        return false;
    }
    let Some(name) = rt.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("calibration");
    let prefix = format!(".{stem}.");
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let (name, prefix) = (name.to_lowercase(), prefix.to_lowercase());
    name.strip_prefix(&prefix)
        .and_then(|s| s.strip_suffix(".tmp"))
        .and_then(|m| m.split_once('.'))
        .is_some_and(|(pid, seq)| {
            !pid.is_empty()
                && !seq.is_empty()
                && pid.bytes().all(|b| b.is_ascii_digit())
                && seq.bytes().all(|b| b.is_ascii_digit())
        })
}

/// Validate that a side-output path does not collide with any protected input, output,
/// directory, or atomic temp sibling.
pub(crate) fn validate_against_protected(
    dest: &Path,
    protected: &ProtectedPaths,
    label: &str,
) -> anyhow::Result<()> {
    let d = format_path_redacted(dest);
    if dest.is_symlink() && !dest.exists() {
        bail!("{label} {d} is a dangling symlink");
    }
    for other in &protected.files {
        if paths_collide(dest, other) {
            bail!(
                "{label} {d} must be distinct from command inputs and outputs ({})",
                format_path_redacted(other)
            );
        }
    }
    for dir in &protected.directories {
        if path_is_inside_dir(dest, dir) {
            bail!(
                "{label} {d} must be distinct from command directory ({})",
                format_path_redacted(dir)
            );
        }
    }
    #[cfg(feature = "profiling")]
    for target in &protected.atomic_save_targets {
        if collides_with_atomic_temp_sibling(dest, target) {
            bail!(
                "{label} {d} must be distinct from temporary output for {}",
                format_path_redacted(target)
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_ffmpeg_path_strips_deep_nested_file_prefixes_in_linear_time() {
        let mut protected = ProtectedPaths::default();
        let deep = format!("{}a.mp4", "file:".repeat(10_000));
        protected.push_ffmpeg_path(&deep);
        assert!(
            protected.files.len() <= 4,
            "nested file: prefixes must not store O(k) intermediate paths, got {}",
            protected.files.len()
        );
        assert!(
            validate_against_protected(Path::new("a.mp4"), &protected, "output").is_err(),
            "deep nested file: target must remain protected"
        );

        let mut nested9 = ProtectedPaths::default();
        let nine = format!("{}mic.wav", "file:".repeat(9));
        nested9.push_ffmpeg_path(&nine);
        assert!(
            validate_against_protected(Path::new("mic.wav"), &nested9, "output").is_err(),
            "9x nested file: target must remain protected"
        );

        let mut nested2 = ProtectedPaths::default();
        nested2.push_ffmpeg_path("file:file:nested.mp4");
        assert!(
            validate_against_protected(Path::new("file:nested.mp4"), &nested2, "output").is_err(),
            "single-stripped file: escape target must remain protected"
        );
        assert!(
            validate_against_protected(Path::new("nested.mp4"), &nested2, "output").is_err(),
            "fully stripped file: target must remain protected"
        );

        let mut rfc = ProtectedPaths::default();
        let deep_rfc = format!("{}//localhost/tmp/clip.mp4", "file:".repeat(5_000));
        rfc.push_ffmpeg_path(&deep_rfc);
        assert!(rfc.files.len() <= 5, "got {} stored paths", rfc.files.len());
        assert!(
            validate_against_protected(Path::new("/tmp/clip.mp4"), &rfc, "output").is_err(),
            "deep nested file://localhost target must remain protected"
        );
    }
}
