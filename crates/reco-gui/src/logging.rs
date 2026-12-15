//! GUI log persistence, 2-file rotation, and bug-report redaction.
//!
//! Keeps release logs in a writable per-user directory, rotates `reco-gui.log`
//! into `reco-gui.prev.log` without deleting crash context, and scrubs user
//! home paths and URI secrets before attaching log tails to bug reports.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Maximum bytes in the active GUI log file before rotating to `.prev.log`.
pub(crate) const LOG_MAX_BYTES: u64 = 2 * 1024 * 1024;

/// Platform-appropriate directory for GUI log files.
///
/// Uses `directories::ProjectDirs::from("", "", "reco")` (matching
/// [`crate::settings`]) so logs always land in a writable per-user directory
/// rather than next to the installed executable:
/// - Windows: `%LOCALAPPDATA%\reco\data\logs`
/// - Linux: `$XDG_DATA_HOME/reco/logs` (default `~/.local/share/reco/logs`)
/// - macOS: `~/Library/Logs/reco` (falling back to `ProjectDirs::data_local_dir`)
pub(crate) fn log_dir() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        if let Some(base) = directories::BaseDirs::new() {
            return Some(base.home_dir().join("Library/Logs/reco"));
        }
    }
    directories::ProjectDirs::from("", "", "reco").map(|d| d.data_local_dir().join("logs"))
}

/// Active GUI log file path (`<log_dir>/reco-gui.log`).
pub(crate) fn log_file_path() -> Option<PathBuf> {
    log_dir().map(|dir| dir.join("reco-gui.log"))
}

/// Rotated companion log path (`<stem>.prev.<ext>`, e.g. `reco-gui.prev.log`).
pub(crate) fn prev_log_path(log_path: &Path) -> PathBuf {
    let Some(stem) = log_path.file_stem() else {
        return log_path.with_extension("prev.log");
    };
    let mut name = stem.to_os_string();
    match log_path.extension() {
        Some(ext) => {
            name.push(".prev.");
            name.push(ext);
        }
        None => name.push(".prev"),
    }
    log_path.with_file_name(name)
}

/// Move `log_path` to its `.prev.log` sibling, removing any older `.prev.log`
/// first so overwriting works on Windows where `fs::rename` fails if the
/// destination exists.
pub(crate) fn rotate_log_file(log_path: &Path) -> io::Result<()> {
    let prev = prev_log_path(log_path);
    match fs::remove_file(&prev) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    match fs::rename(log_path, &prev) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Bounded 2-file rotating log writer (`<name>.log` and `<name>.prev.log`).
///
/// Rotates at open time when an existing log already meets or exceeds
/// `max_bytes`, and rotates in-session whenever a write would cross
/// `max_bytes`. Wrapped in `std::sync::Mutex` to satisfy
/// `tracing_subscriber::fmt::MakeWriter`.
pub(crate) struct RotatingLogWriter {
    path: PathBuf,
    max_bytes: u64,
    written: u64,
    file: Option<File>,
}

impl RotatingLogWriter {
    /// Open or create `path`, rotating an oversized existing file into
    /// `.prev.log` so prior crash context is preserved.
    pub(crate) fn open(path: PathBuf, max_bytes: u64) -> io::Result<Self> {
        let max_bytes = max_bytes.max(1);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let existing_len = path.metadata().map(|m| m.len()).unwrap_or(0);
        let mut truncate_fallback = false;
        if existing_len >= max_bytes && rotate_log_file(&path).is_err() {
            truncate_fallback = true;
        }

        let mut opts = File::options();
        opts.create(true).write(true);
        if truncate_fallback {
            opts.truncate(true);
        } else {
            opts.append(true);
        }
        let file = opts.open(&path)?;
        let written = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            path,
            max_bytes,
            written,
            file: Some(file),
        })
    }

    fn reopen_active(&mut self) -> io::Result<()> {
        let file = File::options().create(true).append(true).open(&self.path)?;
        self.written = file.metadata().map(|m| m.len()).unwrap_or(0);
        self.file = Some(file);
        Ok(())
    }

    fn rotate_now(&mut self) -> io::Result<()> {
        self.rotate_with_opener(|path, rotated| {
            let mut opts = File::options();
            opts.create(true).write(true);
            if rotated {
                opts.append(true);
            } else {
                opts.truncate(true);
            }
            opts.open(path)
        })
    }

    fn rotate_with_opener<F>(&mut self, open_active: F) -> io::Result<()>
    where
        F: FnOnce(&Path, bool) -> io::Result<File>,
    {
        // Close the active file handle before renaming (required on Windows).
        if let Some(mut f) = self.file.take() {
            let _ = f.flush();
        }
        let rotated = rotate_log_file(&self.path).is_ok();
        if rotated {
            // Active file is now safely moved to `.prev.log`; reset written so
            // a failed reopen retries `reopen_active()` instead of rotating
            // again and deleting `.prev.log`.
            self.written = 0;
        }
        let file = open_active(&self.path, rotated)?;
        self.written = file.metadata().map(|m| m.len()).unwrap_or(0);
        self.file = Some(file);
        Ok(())
    }
}

impl Write for RotatingLogWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.file.is_none() {
            self.reopen_active()?;
        }
        if self.written > 0 && self.written.saturating_add(buf.len() as u64) > self.max_bytes {
            self.rotate_now()?;
        }
        let Some(file) = self.file.as_mut() else {
            return Err(io::Error::other("log file unavailable after rotation"));
        };
        let n = file.write(buf)?;
        self.written = self.written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(file) = self.file.as_mut() {
            file.flush()?;
        }
        Ok(())
    }
}

/// Read up to `max_lines` trailing lines across `prev_log_path(log_path)` and
/// `log_path` so a recent rotation right after a crash still surfaces crash
/// lines in bug reports.
pub(crate) fn read_log_tail(log_path: &Path, max_lines: usize) -> Option<String> {
    if max_lines == 0 {
        return None;
    }
    let current = fs::read_to_string(log_path).ok();
    let current_lines: Vec<&str> = current
        .as_deref()
        .map(|s| s.lines().collect())
        .unwrap_or_default();

    let prev = if current_lines.len() < max_lines {
        fs::read_to_string(prev_log_path(log_path)).ok()
    } else {
        None
    };

    if current.is_none() && prev.is_none() {
        return None;
    }

    let mut out = Vec::with_capacity(max_lines.min(current_lines.len() + 64));
    if let Some(prev_text) = prev.as_deref() {
        let prev_lines: Vec<&str> = prev_text.lines().collect();
        let remaining = max_lines.saturating_sub(current_lines.len());
        let start = prev_lines.len().saturating_sub(remaining);
        out.extend_from_slice(&prev_lines[start..]);
    }
    let cur_start = current_lines.len().saturating_sub(max_lines);
    out.extend_from_slice(&current_lines[cur_start..]);
    Some(out.join("\n"))
}

/// Ensure the logs directory exists and open it using the supplied opener.
pub(crate) fn open_logs_folder_with<F>(dir: Option<PathBuf>, open_dir: F) -> Result<(), String>
where
    F: FnOnce(&Path) -> io::Result<()>,
{
    let dir = dir.ok_or_else(|| "Could not resolve logs directory.".to_string())?;
    fs::create_dir_all(&dir).map_err(|e| format!("Could not create logs directory: {e}"))?;
    open_dir(&dir).map_err(|e| format!("Could not open logs directory: {e}"))
}

/// Scrub privacy-sensitive paths and URI credentials/stream keys from log
/// lines before attaching them to a bug report.
///
/// Redacts:
/// - The current user's home directory (when resolvable) and generic
///   `/home/<user>/`, `/Users/<user>/`, and `<drive>:\Users\<user>\` (with
///   forward/back/escaped slashes, case-insensitive) to `<HOME>/`
/// - URI userinfo (`rtsp://user:pass@host` -> `rtsp://<redacted>@host`)
/// - RTMP/RTMPS stream keys (`rtmp(s)://host/app/<key>` ->
///   `rtmp(s)://host/app/<redacted>`)
pub(crate) fn scrub_log_lines_for_bug_report(text: &str) -> String {
    let home = directories::BaseDirs::new().map(|d| d.home_dir().to_string_lossy().into_owned());
    scrub_log_lines_with_home(text, home.as_deref())
}

fn scrub_log_lines_with_home(text: &str, current_home: Option<&str>) -> String {
    let uris_scrubbed = redact_uris(text);
    let current_home_scrubbed = match current_home {
        Some(home) => redact_current_home(&uris_scrubbed, home),
        None => uris_scrubbed,
    };
    redact_generic_home_paths(&current_home_scrubbed)
}

fn is_uri_stop_char(c: char) -> bool {
    c.is_whitespace() || matches!(c, '"' | '<' | '>' | '|')
}

fn count_byte(s: &str, target: u8) -> usize {
    s.bytes().filter(|&b| b == target).count()
}

fn find_scheme_start(bytes: &[u8], min_start: usize, sep: usize) -> Option<usize> {
    let mut scheme_start = sep;
    while scheme_start > min_start {
        let b = bytes[scheme_start - 1];
        if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.') {
            scheme_start -= 1;
        } else {
            break;
        }
    }
    let scheme_bytes = &bytes[scheme_start..sep];
    let valid_boundary = scheme_start == 0 || bytes[scheme_start - 1] != b'_';
    (valid_boundary && scheme_bytes.len() >= 2 && scheme_bytes[0].is_ascii_alphabetic())
        .then_some(scheme_start)
}

fn find_next_uri_start(input: &str, from: usize, end: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    let mut pos = from;
    while let Some(rel) = input[pos..end].find("://") {
        let sep = pos + rel;
        if let Some(scheme_start) = find_scheme_start(bytes, from, sep) {
            return Some(scheme_start);
        }
        pos = sep + 3;
    }
    None
}

fn is_path_stop_char(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '/' | '\\' | '"' | '\'' | ')' | ']' | '}' | ',' | ';' | ':' | '<' | '>' | '|'
        )
}

fn redact_uris(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;
    let mut search_from = 0;

    while let Some(rel_sep) = input[search_from..].find("://") {
        let sep = search_from + rel_sep;
        let Some(scheme_start) = find_scheme_start(bytes, cursor, sep) else {
            search_from = sep + 3;
            continue;
        };

        let rest_start = sep + 3;
        let mut uri_end = input[rest_start..]
            .find(is_uri_stop_char)
            .map(|offset| rest_start + offset)
            .unwrap_or(input.len());
        // Stop before any chained `<scheme>://` (e.g. `rtsp://cam1;rtsp://...`)
        // so a pathless first URI never swallows a following URI's authority.
        if let Some(next_uri) = find_next_uri_start(input, rest_start, uri_end) {
            uri_end = next_uri;
        }
        // Trim trailing list/sentence delimiters, quotes, and unmatched closing
        // brackets without truncating IPv6 hosts or RFC 3986 sub-delims in
        // userinfo or stream keys.
        while uri_end > rest_start {
            let slice = &input[rest_start..uri_end];
            let Some(last) = slice.chars().next_back() else {
                break;
            };
            let trim = match last {
                ',' | ';' | '\'' => true,
                ')' => count_byte(slice, b')') > count_byte(slice, b'('),
                ']' => count_byte(slice, b']') > count_byte(slice, b'['),
                '}' => count_byte(slice, b'}') > count_byte(slice, b'{'),
                _ => false,
            };
            if trim {
                uri_end -= last.len_utf8();
            } else {
                break;
            }
        }

        let scheme = &input[scheme_start..sep];
        let rest = &input[rest_start..uri_end];

        out.push_str(&input[cursor..scheme_start]);
        out.push_str(scheme);
        out.push_str("://");

        let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let authority = &rest[..auth_end];
        let tail = &rest[auth_end..];

        if let Some(at) = authority.rfind('@') {
            out.push_str("<redacted>@");
            out.push_str(&authority[at + 1..]);
        } else {
            out.push_str(authority);
        }

        if scheme.eq_ignore_ascii_case("rtmp") || scheme.eq_ignore_ascii_case("rtmps") {
            redact_rtmp_tail(tail, &mut out);
            cursor = uri_end;
            search_from = uri_end;
        } else {
            // Advance past the authority only so a nested or delimiter-joined
            // URI in the remaining text (e.g. `rtsp://a:b@h1/s;rtsp://c:d@h2/s`)
            // is still scanned and redacted.
            cursor = rest_start + auth_end;
            search_from = cursor;
        }
    }

    out.push_str(&input[cursor..]);
    out
}

fn redact_rtmp_tail(tail: &str, out: &mut String) {
    if let Some(after_slash) = tail.strip_prefix('/') {
        let redact_after = match (after_slash.find('/'), after_slash.find(['?', '#'])) {
            (Some(slash_idx), Some(q_idx)) => Some(slash_idx.min(q_idx)),
            (Some(idx), None) | (None, Some(idx)) => Some(idx),
            (None, None) => None,
        };
        if let Some(idx) = redact_after {
            // Keep `/<app>/` (or `/<app>?`) and redact the stream key / query.
            let secret_start = 1 + idx + 1;
            out.push_str(&tail[..secret_start]);
            if secret_start < tail.len() {
                out.push_str("<redacted>");
            }
        } else {
            out.push_str(tail);
        }
    } else if let Some(first) = tail.chars().next() {
        out.push(first);
        if tail.len() > first.len_utf8() {
            out.push_str("<redacted>");
        }
    }
}

fn has_home_start_boundary(s: &str, idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let prefix = &s[..idx];
    if prefix.ends_with("://") || prefix.ends_with(":///") {
        return true;
    }
    let Some(prev) = prefix.chars().next_back() else {
        return true;
    };
    !(prev.is_ascii_alphanumeric() || matches!(prev, '_' | '-' | '.' | '/' | '\\'))
}

fn redact_current_home(input: &str, current_home: &str) -> String {
    let trimmed = current_home
        .strip_prefix(r"\\?\")
        .or_else(|| current_home.strip_prefix("//?/"))
        .unwrap_or(current_home)
        .trim_end_matches(['/', '\\']);
    if trimmed.is_empty()
        || (trimmed.len() == 2
            && trimmed.as_bytes()[0].is_ascii_alphabetic()
            && trimmed.as_bytes()[1] == b':')
    {
        return input.to_string();
    }

    let is_windows_drive = trimmed.len() >= 2
        && trimmed.as_bytes()[0].is_ascii_alphabetic()
        && trimmed.as_bytes()[1] == b':';

    let mut variants: Vec<(String, bool)> = Vec::new();
    if is_windows_drive {
        let bs = trimmed.replace('/', "\\");
        let double_bs = bs.replace('\\', "\\\\");
        let fs = trimmed.replace('\\', "/");
        variants.push((format!(r"\\\\?\\{double_bs}"), true));
        variants.push((format!(r"\\?\{bs}"), false));
        variants.push((format!("//?/{fs}"), false));
        variants.push((double_bs, true));
        variants.push((bs, false));
        variants.push((fs, false));
    } else {
        variants.push((trimmed.to_string(), false));
        if trimmed.contains('\\') {
            variants.push((trimmed.replace('\\', "\\\\"), true));
            variants.push((trimmed.replace('\\', "/"), false));
        }
    }
    variants.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    variants.dedup_by(|a, b| a.0 == b.0);

    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let rest = &input[i..];
        let matched = if has_home_start_boundary(input, i) {
            variants.iter().find_map(|(pat, double_bs)| {
                let prefix = rest.get(..pat.len())?;
                let eq = if is_windows_drive {
                    prefix.eq_ignore_ascii_case(pat)
                } else {
                    prefix == pat
                };
                if !eq {
                    return None;
                }
                let after = &rest[pat.len()..];
                if *double_bs && after.starts_with("\\\\") {
                    Some((pat.len() + 2, true))
                } else if after.starts_with('/') || after.starts_with('\\') {
                    Some((pat.len() + 1, true))
                } else if after.is_empty() || after.chars().next().is_some_and(is_path_stop_char) {
                    Some((pat.len(), false))
                } else {
                    None
                }
            })
        } else {
            None
        };

        if let Some((consumed, had_sep)) = matched {
            out.push_str(if had_sep { "<HOME>/" } else { "<HOME>" });
            i += consumed;
        } else if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn redact_generic_home_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let rest = &input[i..];
        if has_home_start_boundary(input, i)
            && let Some((consumed, had_sep)) =
                match_unix_home(rest).or_else(|| match_windows_home(rest))
        {
            out.push_str(if had_sep { "<HOME>/" } else { "<HOME>" });
            i += consumed;
            continue;
        }
        if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn match_unix_home(rest: &str) -> Option<(usize, bool)> {
    let prefix_len = if rest.starts_with("/home/") {
        "/home/".len()
    } else if rest.starts_with("/Users/") {
        "/Users/".len()
    } else {
        return None;
    };
    let after_prefix = &rest[prefix_len..];
    let user_len = after_prefix
        .find(is_path_stop_char)
        .unwrap_or(after_prefix.len());
    if user_len == 0 {
        return None;
    }
    let after_user = &after_prefix[user_len..];
    if after_user.starts_with('/') || after_user.starts_with('\\') {
        Some((prefix_len + user_len + 1, true))
    } else {
        Some((prefix_len + user_len, false))
    }
}

fn match_sep(s: &str) -> Option<(usize, bool)> {
    if s.starts_with("\\\\") {
        Some((2, true))
    } else if s.starts_with('\\') || s.starts_with('/') {
        Some((1, false))
    } else {
        None
    }
}

fn match_windows_home(rest: &str) -> Option<(usize, bool)> {
    let (verbatim_len, verbatim_double_bs) = if rest.starts_with(r"\\\\?\\") {
        (r"\\\\?\\".len(), true)
    } else if rest.starts_with(r"\\?\") || rest.starts_with("//?/") {
        (4, false)
    } else {
        (0, false)
    };
    let drive_rest = &rest[verbatim_len..];
    let bytes = drive_rest.as_bytes();
    if bytes.len() < 9 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' {
        return None;
    }
    let (sep1_len, double_bs) = match_sep(&drive_rest[2..])?;
    let double_bs = double_bs || verbatim_double_bs;
    let users_start = 2 + sep1_len;
    let users_slice = drive_rest.get(users_start..users_start + 5)?;
    if !users_slice.eq_ignore_ascii_case("users") {
        return None;
    }
    let (sep2_len, _) = match_sep(&drive_rest[users_start + 5..])?;
    let user_start = users_start + 5 + sep2_len;
    let after_prefix = &drive_rest[user_start..];
    let user_len = after_prefix
        .find(is_path_stop_char)
        .unwrap_or(after_prefix.len());
    if user_len == 0 {
        return None;
    }
    let after_user = &after_prefix[user_len..];
    let total_base = verbatim_len + user_start + user_len;
    if double_bs && after_user.starts_with("\\\\") {
        Some((total_base + 2, true))
    } else if after_user.starts_with('\\') || after_user.starts_with('/') {
        Some((total_base + 1, true))
    } else {
        Some((total_base, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_preserves_prior_crash_log_at_startup_and_in_session() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("reco-gui.log");
        let prev_path = prev_log_path(&log_path);
        assert_eq!(prev_path, dir.path().join("reco-gui.prev.log"));

        // Simulate an oversized log from a crashed session.
        let crash_payload = "ERROR panic: gpu device lost\n".repeat(4);
        fs::write(&log_path, &crash_payload).unwrap();

        // Relaunching with a threshold <= existing size rotates instead of deleting.
        let mut writer = RotatingLogWriter::open(log_path.clone(), 64).unwrap();
        assert_eq!(fs::read_to_string(&prev_path).unwrap(), crash_payload);
        assert_eq!(fs::read_to_string(&log_path).unwrap(), "");

        // Writing within the threshold stays in the active file.
        writer.write_all(b"INFO startup ok\n").unwrap();
        writer.flush().unwrap();
        assert_eq!(fs::read_to_string(&log_path).unwrap(), "INFO startup ok\n");
        assert_eq!(fs::read_to_string(&prev_path).unwrap(), crash_payload);

        // Crossing the threshold mid-session rotates active -> .prev.log
        // (overwriting the older .prev.log cleanly) and starts a fresh active log.
        let big_line = "WARN frame stall diagnostic line exceeding limit here!!\n";
        writer.write_all(big_line.as_bytes()).unwrap();
        writer.flush().unwrap();

        assert_eq!(fs::read_to_string(&prev_path).unwrap(), "INFO startup ok\n");
        assert_eq!(fs::read_to_string(&log_path).unwrap(), big_line);

        // Bug-report tail bridges .prev.log + active .log when active has few lines.
        let tail = read_log_tail(&log_path, 10).unwrap();
        assert!(tail.contains("INFO startup ok"), "tail: {tail}");
        assert!(tail.contains("WARN frame stall"), "tail: {tail}");
    }

    #[test]
    fn scrub_redacts_home_paths_across_platforms() {
        let raw = "\
INFO Loaded /home/alice/videos/match.mp4
INFO Calibration \"/Users/bob.smith/Library/Application Support/reco/cal.json\"
WARN Failed to open C:\\Users\\Charlie\\Videos\\left.mp4
WARN Alt slash c:/users/diana/recordings/out.mp4
DEBUG Debug path \"D:\\\\Users\\\\Eve\\\\Desktop\\\\clip.mp4\"
INFO URI file:///home/frank/clip.mp4
INFO Custom /mnt/profiles/grace/game.mp4
INFO Non-home /var/log/reco.log and foo/home/not_a_home
";
        let scrubbed = scrub_log_lines_with_home(raw, Some("/mnt/profiles/grace"));
        assert!(!scrubbed.contains("alice"), "{scrubbed}");
        assert!(!scrubbed.contains("bob.smith"), "{scrubbed}");
        assert!(!scrubbed.contains("Charlie"), "{scrubbed}");
        assert!(!scrubbed.contains("diana"), "{scrubbed}");
        assert!(!scrubbed.contains("Eve"), "{scrubbed}");
        assert!(!scrubbed.contains("frank"), "{scrubbed}");
        assert!(!scrubbed.contains("grace"), "{scrubbed}");

        assert!(
            scrubbed.contains("Loaded <HOME>/videos/match.mp4"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("\"<HOME>/Library/Application Support/reco/cal.json\""),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("open <HOME>/Videos\\left.mp4"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("slash <HOME>/recordings/out.mp4"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("\"<HOME>/Desktop\\\\clip.mp4\""),
            "{scrubbed}"
        );
        assert!(scrubbed.contains("file://<HOME>/clip.mp4"), "{scrubbed}");
        assert!(scrubbed.contains("Custom <HOME>/game.mp4"), "{scrubbed}");
        assert!(scrubbed.contains("/var/log/reco.log"), "{scrubbed}");
        assert!(scrubbed.contains("foo/home/not_a_home"), "{scrubbed}");
    }

    #[test]
    fn scrub_redacts_current_windows_home_with_spaces() {
        let raw = r#"INFO Opening C:\Users\Jane Doe\Videos\match.mp4 and "C:\\Users\\Jane Doe\\cal.json""#;
        let scrubbed = scrub_log_lines_with_home(raw, Some(r"C:\Users\Jane Doe"));
        assert!(!scrubbed.contains("Jane"), "{scrubbed}");
        assert!(!scrubbed.contains("Doe"), "{scrubbed}");
        assert!(
            scrubbed.contains("Opening <HOME>/Videos\\match.mp4"),
            "{scrubbed}"
        );
        assert!(scrubbed.contains("\"<HOME>/cal.json\""), "{scrubbed}");
    }

    #[test]
    fn scrub_redacts_uri_userinfo_and_rtmp_stream_keys() {
        let raw = "\
INFO Connecting rtsp://admin:s3cr@t@192.168.1.20:554/stream1?subtype=0
WARN Retry rtsps://user:pass@cam.example.com/live
INFO Publish rtmp://a.rtmp.youtube.com/live2/xxxx-yyyy-zzzz
INFO Publish rtmps://live-api-s.facebook.com:443/rtmp/FB-12345-secret?ds=1&s_l=1
INFO Auth publish rtmp://broadcaster:pw@ingest.example.com/live/my_secret_key
INFO Tee tee:[f=mp4]out.mp4|rtmp://ingest.twitch.tv/app/live_999_secret
INFO App-only rtmp://127.0.0.1/live and docs https://github.com/reco-project/video-stitcher
";
        let scrubbed = scrub_log_lines_with_home(raw, None);
        assert!(!scrubbed.contains("admin:s3cr@t"), "{scrubbed}");
        assert!(!scrubbed.contains("user:pass"), "{scrubbed}");
        assert!(!scrubbed.contains("xxxx-yyyy-zzzz"), "{scrubbed}");
        assert!(!scrubbed.contains("FB-12345-secret"), "{scrubbed}");
        assert!(!scrubbed.contains("broadcaster:pw"), "{scrubbed}");
        assert!(!scrubbed.contains("my_secret_key"), "{scrubbed}");
        assert!(!scrubbed.contains("live_999_secret"), "{scrubbed}");

        assert!(
            scrubbed.contains("rtsp://<redacted>@192.168.1.20:554/stream1?subtype=0"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("rtsps://<redacted>@cam.example.com/live"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("rtmp://a.rtmp.youtube.com/live2/<redacted>"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("rtmps://live-api-s.facebook.com:443/rtmp/<redacted>"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("rtmp://<redacted>@ingest.example.com/live/<redacted>"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("tee:[f=mp4]out.mp4|rtmp://ingest.twitch.tv/app/<redacted>"),
            "{scrubbed}"
        );
        assert!(scrubbed.contains("rtmp://127.0.0.1/live "), "{scrubbed}");
        assert!(
            scrubbed.contains("https://github.com/reco-project/video-stitcher"),
            "{scrubbed}"
        );
    }

    #[test]
    fn scrub_redacts_ipv6_rtmp_and_semicolon_userinfo_uris() {
        let raw = "\
INFO Publish rtmp://[::1]:1935/live/SECRET_KEY
INFO Bracketed [rtmp://[::1]:1935/live/BRACKET_SECRET], next
INFO Auth rtsp://user:pass;word@camera/live, rtsp://a:b,c@cam2/s;rtsp://d:e@cam3/s
INFO Pathless rtsp://cam1;rtsp://user:pass@cam2/live
INFO Subdelims (rtsp://user:pa)ss@camera/live) and 'rtsp://user:pa'ss@camera/live'
";
        let scrubbed = scrub_log_lines_with_home(raw, None);
        assert!(!scrubbed.contains("SECRET_KEY"), "{scrubbed}");
        assert!(!scrubbed.contains("BRACKET_SECRET"), "{scrubbed}");
        assert!(!scrubbed.contains("pass;word"), "{scrubbed}");
        assert!(!scrubbed.contains("a:b,c"), "{scrubbed}");
        assert!(!scrubbed.contains("d:e"), "{scrubbed}");
        assert!(!scrubbed.contains("user:pass"), "{scrubbed}");
        assert!(!scrubbed.contains("pa)ss"), "{scrubbed}");
        assert!(!scrubbed.contains("pa'ss"), "{scrubbed}");

        assert!(
            scrubbed.contains("Publish rtmp://[::1]:1935/live/<redacted>"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("Bracketed [rtmp://[::1]:1935/live/<redacted>], next"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains(
                "Auth rtsp://<redacted>@camera/live, rtsp://<redacted>@cam2/s;rtsp://<redacted>@cam3/s"
            ),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("Pathless rtsp://cam1;rtsp://<redacted>@cam2/live"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains(
                "Subdelims (rtsp://<redacted>@camera/live) and 'rtsp://<redacted>@camera/live'"
            ),
            "{scrubbed}"
        );
    }

    #[test]
    fn scrub_redacts_windows_verbatim_paths() {
        let raw = concat!(
            "INFO Canonical \\\\?\\C:\\Users\\Alice\\Videos\\clip.mp4\n",
            "DEBUG Debug \"\\\\\\\\?\\\\C:\\\\Users\\\\Bob\\\\Videos\\\\clip.mp4\"\n",
            "INFO Slash //?/C:/Users/Carol/Videos/clip.mp4\n",
            "INFO Spaces \\\\?\\C:\\Users\\Jane Doe\\Videos\\clip.mp4\n",
            "DEBUG SpacesDebug \"\\\\\\\\?\\\\C:\\\\Users\\\\Jane Doe\\\\cal.json\"\n",
        );
        let scrubbed = scrub_log_lines_with_home(raw, Some(r"C:\Users\Jane Doe"));
        assert!(!scrubbed.contains("Alice"), "{scrubbed}");
        assert!(!scrubbed.contains("Bob"), "{scrubbed}");
        assert!(!scrubbed.contains("Carol"), "{scrubbed}");
        assert!(!scrubbed.contains("Jane"), "{scrubbed}");
        assert!(!scrubbed.contains("Doe"), "{scrubbed}");

        assert!(
            scrubbed.contains("Canonical <HOME>/Videos\\clip.mp4"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("Debug \"<HOME>/Videos\\\\clip.mp4\""),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("Slash <HOME>/Videos/clip.mp4"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("Spaces <HOME>/Videos\\clip.mp4"),
            "{scrubbed}"
        );
        assert!(
            scrubbed.contains("SpacesDebug \"<HOME>/cal.json\""),
            "{scrubbed}"
        );
    }

    #[test]
    fn failed_reopen_after_rotation_preserves_prev_log() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("reco-gui.log");
        let prev_path = prev_log_path(&log_path);

        let mut writer = RotatingLogWriter::open(log_path.clone(), 32).unwrap();
        writer.write_all(b"ERROR crash context\n").unwrap();
        writer.flush().unwrap();

        // Simulate `rotate_log_file` succeeding while reopening the active file fails.
        let err = writer
            .rotate_with_opener(|_, rotated| {
                assert!(rotated);
                Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated reopen failure",
                ))
            })
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(
            fs::read_to_string(&prev_path).unwrap(),
            "ERROR crash context\n"
        );

        // Block `log_path` with a directory so subsequent reopen fails too; `.prev.log`
        // must remain intact instead of being deleted by a duplicate rotation.
        fs::create_dir(&log_path).unwrap();
        assert!(writer.write_all(b"WARN blocked write\n").is_err());
        assert_eq!(
            fs::read_to_string(&prev_path).unwrap(),
            "ERROR crash context\n"
        );

        // Once the active path is available again, writes recover and `.prev.log`
        // still preserves the rotated crash log.
        fs::remove_dir(&log_path).unwrap();
        writer.write_all(b"INFO recovered\n").unwrap();
        writer.flush().unwrap();
        assert_eq!(fs::read_to_string(&log_path).unwrap(), "INFO recovered\n");
        assert_eq!(
            fs::read_to_string(&prev_path).unwrap(),
            "ERROR crash context\n"
        );
    }

    #[test]
    fn open_logs_folder_creates_missing_dir_before_opening() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("reco").join("logs");
        assert!(!nested.exists());

        let mut opened = None;
        open_logs_folder_with(Some(nested.clone()), |path| {
            assert!(path.is_dir());
            opened = Some(path.to_path_buf());
            Ok(())
        })
        .unwrap();

        assert_eq!(opened.as_deref(), Some(nested.as_path()));
        assert!(nested.is_dir());
    }

    #[test]
    fn log_file_path_uses_user_data_dir_not_executable_dir() {
        let path = log_file_path().expect("platform log_file_path should resolve");
        assert_eq!(
            path.file_name().and_then(|n| n.to_str()),
            Some("reco-gui.log")
        );
        if let Ok(exe) = std::env::current_exe()
            && let Some(exe_dir) = exe.parent()
        {
            assert_ne!(path.parent(), Some(exe_dir));
        }
    }
}
