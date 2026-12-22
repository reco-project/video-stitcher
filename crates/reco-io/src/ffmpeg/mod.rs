//! FFmpeg-based video decode and encode.
//!
//! Handles file I/O and network protocols (RTMP, SRT, RTSP).
//! Supports hardware-accelerated decode (NVDEC, VA-API) and
//! encode (NVENC, VideoToolbox, QSV).

pub mod calibration_io;
mod color;
pub mod decoder;
pub mod encoder;
mod encoder_timing;
mod hevc_color;
mod hw_upload;
pub(crate) mod live_audio;

pub use color::{ColorMetadata, HdrStaticMetadata};

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_int, c_void};
use std::sync::Once;
use std::sync::atomic::{AtomicI32, AtomicPtr, Ordering};

static FFMPEG_INIT: Once = Once::new();
static FFMPEG_LOG_LEVEL: AtomicI32 = AtomicI32::new(ffmpeg_next::sys::AV_LOG_ERROR);
static AV_LOG_FORMAT_LINE2: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

const MAX_FFMPEG_LINE_BYTES: usize = 4096;
const TRUNCATED_FFMPEG_LINE_NOTICE: &str = "<truncated ffmpeg log line omitted>";

#[derive(Default)]
struct FfmpegLineBuffer {
    buf: String,
    truncated: bool,
}

impl FfmpegLineBuffer {
    /// Assemble partial `av_log` chunks into complete `\n`-terminated records
    /// before scrubbing so credentials split across chunks or truncated mid-URI
    /// never bypass redaction.
    fn push_chunk<'a>(
        &mut self,
        chunk: &'a str,
        was_truncated: bool,
        line_complete: bool,
    ) -> Option<Cow<'a, str>> {
        if was_truncated {
            self.buf.clear();
            if line_complete {
                self.truncated = false;
                return Some(Cow::Borrowed(TRUNCATED_FFMPEG_LINE_NOTICE));
            }
            self.truncated = true;
            return None;
        }
        if self.truncated {
            if line_complete {
                self.truncated = false;
                return Some(Cow::Borrowed(TRUNCATED_FFMPEG_LINE_NOTICE));
            }
            return None;
        }
        if !line_complete {
            if self.buf.len().saturating_add(chunk.len()) > MAX_FFMPEG_LINE_BYTES {
                self.buf.clear();
                self.truncated = true;
            } else {
                self.buf.push_str(chunk);
            }
            return None;
        }
        if self.buf.is_empty() {
            return Some(Cow::Borrowed(chunk));
        }
        if self.buf.len().saturating_add(chunk.len()) > MAX_FFMPEG_LINE_BYTES {
            self.buf.clear();
            return Some(Cow::Borrowed(TRUNCATED_FFMPEG_LINE_NOTICE));
        }
        self.buf.push_str(chunk);
        Some(Cow::Owned(std::mem::take(&mut self.buf)))
    }
}

thread_local! {
    static FFMPEG_PRINT_PREFIX: Cell<c_int> = const { Cell::new(1) };
    static FFMPEG_LINE_BUFFER: RefCell<FfmpegLineBuffer> = const {
        RefCell::new(FfmpegLineBuffer {
            buf: String::new(),
            truncated: false,
        })
    };
}

type AvLogFormatLine2Fn<VaList> = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_char,
    VaList,
    *mut c_char,
    c_int,
    *mut c_int,
) -> c_int;

/// Initialize FFmpeg (safe to call multiple times, only runs once).
pub fn init() {
    FFMPEG_INIT.call_once(|| {
        configure_external_logging();
        ffmpeg_next::init().expect("FFmpeg initialization failed");
    });
}

fn configure_external_logging() {
    // Default to ERROR (not FATAL): real FFmpeg encode/decode errors stay
    // visible for diagnostics, while chatty WARNING/INFO output is suppressed.
    // Override with RECO_FFMPEG_LOG (e.g. `warning`, `info`, `debug`).
    let ffmpeg_level = std::env::var("RECO_FFMPEG_LOG")
        .ok()
        .as_deref()
        .map(ffmpeg_log_level)
        .unwrap_or(ffmpeg_next::sys::AV_LOG_ERROR);

    FFMPEG_LOG_LEVEL.store(ffmpeg_level, Ordering::Relaxed);
    // SAFETY: Called once during FFmpeg initialization inside `FFMPEG_INIT`.
    unsafe {
        ffmpeg_next::sys::av_log_set_level(ffmpeg_level);
    }
    install_av_log_callback(
        ffmpeg_next::sys::av_log_set_callback,
        ffmpeg_next::sys::av_log_format_line2,
    );
}

/// Register our `av_log` bridge while proving at compile time that
/// `av_log_set_callback` and `av_log_format_line2` agree on the target's
/// `va_list` ABI (`*mut __va_list_tag` on x86_64 SysV, `va_list` by value
/// on aarch64/Windows, etc.).
fn install_av_log_callback<VaList>(
    set_callback: unsafe extern "C" fn(
        Option<unsafe extern "C" fn(*mut c_void, c_int, *const c_char, VaList)>,
    ),
    format_line: AvLogFormatLine2Fn<VaList>,
) {
    const {
        assert!(
            std::mem::size_of::<*mut ()>() == std::mem::size_of::<AvLogFormatLine2Fn<VaList>>()
        );
    }
    AV_LOG_FORMAT_LINE2.store(format_line as *const () as *mut (), Ordering::Release);
    // SAFETY: `AV_LOG_FORMAT_LINE2` was published with `Release` above using
    // the exact `AvLogFormatLine2Fn<VaList>` type matching `av_log_callback::<VaList>`.
    unsafe {
        set_callback(Some(av_log_callback::<VaList>));
    }
}

unsafe extern "C" fn av_log_callback<VaList>(
    ptr: *mut c_void,
    level: c_int,
    fmt: *const c_char,
    vl: VaList,
) {
    // FFmpeg packs optional color flags into bits above 0xff for non-negative levels.
    let effective_level = normalize_ffmpeg_level(level);
    let configured_level = FFMPEG_LOG_LEVEL.load(Ordering::Relaxed);
    let Some(rust_level) =
        should_emit_ffmpeg_log(effective_level, configured_level, log::max_level())
    else {
        return;
    };
    if fmt.is_null() {
        return;
    }

    // Never unwind across the C FFI boundary, even if a downstream logger panics.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !log::log_enabled!(target: "ffmpeg", rust_level) {
            return;
        }
        let raw_format_line = AV_LOG_FORMAT_LINE2.load(Ordering::Acquire);
        if raw_format_line.is_null() {
            return;
        }
        // SAFETY: `install_av_log_callback` stored `av_log_format_line2` with the exact
        // `AvLogFormatLine2Fn<VaList>` signature matching this monomorphization, and
        // `size_of::<*mut ()>() == size_of::<AvLogFormatLine2Fn<VaList>>()` was asserted.
        let format_line: AvLogFormatLine2Fn<VaList> =
            unsafe { std::mem::transmute_copy(&raw_format_line) };

        let mut buf = [0u8; 1024];
        let mut print_prefix = FFMPEG_PRINT_PREFIX.try_with(Cell::get).unwrap_or(1);
        // SAFETY: `buf` is a writable stack buffer of length `buf.len()`, `fmt` is non-null,
        // `vl` is the live `va_list` passed by FFmpeg, and `print_prefix` is a valid `c_int`.
        let written = unsafe {
            format_line(
                ptr,
                effective_level,
                fmt,
                vl,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len() as c_int,
                &mut print_prefix,
            )
        };
        let _ = FFMPEG_PRINT_PREFIX.try_with(|cell| cell.set(print_prefix));

        if written <= 0 {
            return;
        }
        let was_truncated = (written as usize) >= buf.len();
        let max_len = (written as usize).min(buf.len() - 1);
        let nul_pos = buf[..max_len]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(max_len);
        let raw = String::from_utf8_lossy(&buf[..nul_pos]);
        let line_complete = print_prefix != 0 || raw.ends_with('\n');
        let assembled = FFMPEG_LINE_BUFFER
            .try_with(|cell| {
                cell.borrow_mut()
                    .push_chunk(&raw, was_truncated, line_complete)
                    .map(Cow::into_owned)
            })
            .ok()
            .flatten();
        let Some(record) = assembled else {
            return;
        };
        let Some(line) = prepare_ffmpeg_log_line(&record) else {
            return;
        };
        log::log!(target: "ffmpeg", rust_level, "{line}");
    }));
}

fn normalize_ffmpeg_level(level: i32) -> i32 {
    if level >= 0 { level & 0xff } else { level }
}

fn ffmpeg_log_level(level: &str) -> i32 {
    match level.trim().to_ascii_lowercase().as_str() {
        "quiet" => ffmpeg_next::sys::AV_LOG_QUIET,
        "panic" => ffmpeg_next::sys::AV_LOG_PANIC,
        "fatal" => ffmpeg_next::sys::AV_LOG_FATAL,
        "error" => ffmpeg_next::sys::AV_LOG_ERROR,
        "warn" | "warning" => ffmpeg_next::sys::AV_LOG_WARNING,
        "info" => ffmpeg_next::sys::AV_LOG_INFO,
        "verbose" => ffmpeg_next::sys::AV_LOG_VERBOSE,
        // Cap `trace` at `AV_LOG_DEBUG`: FFmpeg `AV_LOG_TRACE` emits raw
        // network wire dumps (including per-byte RTSP responses) that must not
        // be persisted to application logs.
        "debug" | "trace" => ffmpeg_next::sys::AV_LOG_DEBUG,
        _ => ffmpeg_next::sys::AV_LOG_ERROR,
    }
}

fn ffmpeg_level_to_rust(level: i32) -> Option<log::Level> {
    if !(0..=ffmpeg_next::sys::AV_LOG_DEBUG).contains(&level) {
        return None;
    }
    Some(if level <= ffmpeg_next::sys::AV_LOG_ERROR {
        log::Level::Error
    } else if level <= ffmpeg_next::sys::AV_LOG_WARNING {
        log::Level::Warn
    } else if level <= ffmpeg_next::sys::AV_LOG_INFO {
        log::Level::Info
    } else {
        log::Level::Debug
    })
}

fn should_emit_ffmpeg_log(
    effective_level: i32,
    configured_level: i32,
    max_rust_level: log::LevelFilter,
) -> Option<log::Level> {
    if effective_level > configured_level {
        return None;
    }
    let rust_level = ffmpeg_level_to_rust(effective_level)?;
    (rust_level <= max_rust_level).then_some(rust_level)
}

fn prepare_ffmpeg_log_line(raw: &str) -> Option<Cow<'_, str>> {
    let trimmed = raw.trim_end_matches(['\r', '\n']);
    if trimmed.trim().is_empty() {
        return None;
    }
    if !trimmed.contains('\n') {
        return Some(scrub_single_ffmpeg_line(trimmed));
    }
    let mut changed = false;
    let mut lines = Vec::new();
    for part in trimmed.split('\n') {
        let part_clean = part.trim_end_matches('\r');
        match scrub_single_ffmpeg_line(part_clean) {
            Cow::Borrowed(s) => lines.push(Cow::Borrowed(s)),
            Cow::Owned(s) => {
                changed = true;
                lines.push(Cow::Owned(s));
            }
        }
    }
    if !changed {
        return Some(Cow::Borrowed(trimmed));
    }
    let mut out = String::with_capacity(trimmed.len());
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(line);
    }
    Some(Cow::Owned(out))
}

fn split_ffmpeg_prefix(line: &str) -> (&str, &str) {
    if line.starts_with('[')
        && let Some(close) = line.find(']')
    {
        let after = &line[close + 1..];
        let ws = after.len() - after.trim_start_matches(' ').len();
        let split = close + 1 + ws;
        return (&line[..split], &line[split..]);
    }
    ("", line)
}

fn strip_ascii_prefix<'a>(s: &'a str, pat: &str) -> Option<(&'a str, &'a str)> {
    let head = s.get(..pat.len())?;
    head.eq_ignore_ascii_case(pat)
        .then_some((head, &s[pat.len()..]))
}

fn redact_header_anywhere(body: &str) -> Option<String> {
    let lower = body.to_ascii_lowercase();
    for header in [
        "proxy-authorization:",
        "authorization:",
        "set-cookie:",
        "cookie:",
        "x-api-key:",
        "x-auth-token:",
    ] {
        let mut search_from = 0;
        while let Some(rel) = lower[search_from..].find(header) {
            let start = search_from + rel;
            let boundary_ok = start == 0
                || !body.as_bytes()[start - 1].is_ascii_alphanumeric()
                    && !matches!(body.as_bytes()[start - 1], b'_' | b'-');
            if boundary_ok {
                let after = &body[start + header.len()..];
                if after.trim().is_empty() {
                    break;
                }
                // Preserve an enclosing closing quote on wrapped FFmpeg messages
                // such as `header='Set-Cookie: ...'` or `line='Authorization: ...'`.
                let closing_quote = start
                    .checked_sub(1)
                    .map(|idx| body.as_bytes()[idx])
                    .filter(|&b| (b == b'\'' || b == b'"') && after.ends_with(b as char))
                    .map(|b| b as char);
                let mut out = String::with_capacity(start + header.len() + 16);
                out.push_str(&body[..start + header.len()]);
                out.push_str(" <redacted>");
                if let Some(q) = closing_quote {
                    out.push(q);
                }
                return Some(out);
            }
            search_from = start + header.len();
        }
    }
    None
}

fn scrub_single_ffmpeg_line(line: &str) -> Cow<'_, str> {
    let uri_scrubbed: Cow<'_, str> = if line.contains("://") {
        Cow::Owned(redact_uris(line))
    } else {
        Cow::Borrowed(line)
    };
    let (prefix, body) = split_ffmpeg_prefix(&uri_scrubbed);

    // Redact HTTP/RTSP auth/cookie headers, including wrapped forms such as
    // `header='Set-Cookie: ...'` and `line='Authorization: ...'`.
    if let Some(redacted_header) = redact_header_anywhere(body) {
        return Cow::Owned(format!("{prefix}{redacted_header}"));
    }

    // Redact bare RTMP stream-key lines emitted by FFmpeg rtmpproto.c at DEBUG.
    for verb in [
        "sending publish command for ",
        "publishing ",
        "unpublishing ",
        "sending play ",
        "deleting stream ",
        "releasing stream ",
        "fcpublish ",
    ] {
        if let Some((matched, rest)) = strip_ascii_prefix(body, verb)
            && !rest.trim().is_empty()
        {
            return Cow::Owned(format!("{prefix}{matched}<redacted>"));
        }
    }

    // Redact key/value secret lines such as `playpath = <key>`, `password = ...`,
    // or `Proto = rtmp, path = /app/<key>, app = app, fname = <key>`.
    if let Some(redacted_kv) = redact_sensitive_kv_line(body) {
        return Cow::Owned(format!("{prefix}{redacted_kv}"));
    }

    uri_scrubbed
}

fn redact_sensitive_kv_line(body: &str) -> Option<String> {
    // Fast check: only allocate if one of the sensitive FFmpeg tokens appears.
    let lower = body.to_ascii_lowercase();
    let has_rtmp_proto_dump =
        lower.contains("proto =") && (lower.contains("fname =") || lower.contains("path ="));
    let has_sensitive_key = [
        "playpath",
        "rtmp_playpath",
        "stream_key",
        "stream key",
        "password",
        "passwd",
        "auth =",
        "auth=",
        "auth:",
        "token =",
        "token=",
        "token:",
    ]
    .iter()
    .any(|k| lower.contains(k));

    if !has_rtmp_proto_dump && !has_sensitive_key {
        return None;
    }

    // Handle `Proto = <proto>, path = <path>, app = <app>, fname = <fname>`
    // using the exact field delimiters rather than bare commas so literal commas
    // inside `app`/`path`/`fname` query strings cannot escape redaction.
    if has_rtmp_proto_dump {
        if let Some(p_idx) = lower.find(", path = ")
            && let Some(a_rel) = lower[p_idx + 9..].find(", app = ")
            && let Some(f_rel) = lower[p_idx + 9 + a_rel + 8..].find(", fname = ")
        {
            let a_idx = p_idx + 9 + a_rel;
            let f_idx = a_idx + 8 + f_rel;
            let proto_part = &body[..p_idx];
            let path_val = body[p_idx + 9..a_idx].trim();
            let app_val = body[a_idx + 8..f_idx].trim();
            let mut redacted_path = String::new();
            redact_rtmp_tail(path_val, &mut redacted_path);
            let mut redacted_app = String::new();
            redact_query_tail(app_val, &mut redacted_app);
            return Some(format!(
                "{proto_part}, path = {redacted_path}, app = {redacted_app}, fname = <redacted>"
            ));
        }
        return Some("Proto = <redacted>".into());
    }

    // Standalone `playpath = <key>`, `rtmp_playpath = <key>`, `password: ...`, etc.
    if let Some((key, val)) = split_kv(body) {
        let key_lc = key.trim().to_ascii_lowercase();
        if matches!(
            key_lc.as_str(),
            "playpath"
                | "rtmp_playpath"
                | "stream_key"
                | "stream key"
                | "password"
                | "passwd"
                | "auth"
                | "token"
        ) && !val.trim().is_empty()
        {
            let sep_idx = key.len();
            let sep = &body[sep_idx..body.len() - val.len()];
            return Some(format!("{key}{sep}<redacted>"));
        }
    }

    None
}

fn split_kv(s: &str) -> Option<(&str, &str)> {
    let sep_pos = s.find(['=', ':'])?;
    let key = &s[..sep_pos];
    let after_sep = &s[sep_pos + 1..];
    let ws = after_sep.len() - after_sep.trim_start_matches(' ').len();
    let val = &after_sep[ws..];
    Some((key.trim_end(), val))
}

fn is_uri_stop_char(c: char) -> bool {
    c.is_whitespace() || matches!(c, '"' | '<' | '>' | '|')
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

pub(crate) fn redact_uris(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;
    let mut search_from = 0;
    let mut token_end = 0;

    while let Some(rel_sep) = input[search_from..].find("://") {
        let sep = search_from + rel_sep;
        let Some(scheme_start) = find_scheme_start(bytes, cursor, sep) else {
            search_from = sep + 3;
            continue;
        };

        let scheme = &input[scheme_start..sep];
        let rest_start = sep + 3;
        if token_end < rest_start {
            token_end = input[rest_start..]
                .find(is_uri_stop_char)
                .map(|offset| rest_start + offset)
                .unwrap_or(input.len());
        }
        let mut uri_end = token_end;
        // Split before any chained `<scheme>://` unless it occurs inside a tail
        // region already being redacted (SRT query or RTMP stream key/query).
        if let Some(next_uri) = find_next_uri_start(input, rest_start, uri_end) {
            let tail_redact_start = scheme_tail_redact_start(scheme, &input[rest_start..next_uri])
                .map(|off| rest_start + off);
            if tail_redact_start.is_none_or(|start| next_uri < start) {
                uri_end = next_uri;
            }
        }
        let mut paren_open = 0usize;
        let mut paren_close = 0usize;
        let mut bracket_open = 0usize;
        let mut bracket_close = 0usize;
        let mut brace_open = 0usize;
        let mut brace_close = 0usize;
        let mut counted = false;
        while uri_end > rest_start {
            // All trimmed delimiters are 7-bit ASCII, so checking the final byte
            // cannot split a multi-byte UTF-8 character.
            let last = bytes[uri_end - 1];
            let trim = match last {
                b',' | b';' | b'\'' => true,
                b')' | b']' | b'}' => {
                    if !counted {
                        for &b in &bytes[rest_start..uri_end] {
                            match b {
                                b'(' => paren_open += 1,
                                b')' => paren_close += 1,
                                b'[' => bracket_open += 1,
                                b']' => bracket_close += 1,
                                b'{' => brace_open += 1,
                                b'}' => brace_close += 1,
                                _ => {}
                            }
                        }
                        counted = true;
                    }
                    match last {
                        b')' if paren_close > paren_open => {
                            paren_close -= 1;
                            true
                        }
                        b']' if bracket_close > bracket_open => {
                            bracket_close -= 1;
                            true
                        }
                        b'}' if brace_close > brace_open => {
                            brace_close -= 1;
                            true
                        }
                        _ => false,
                    }
                }
                _ => false,
            };
            if trim {
                uri_end -= 1;
            } else {
                break;
            }
        }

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
        } else if scheme.eq_ignore_ascii_case("srt")
            || scheme.eq_ignore_ascii_case("http")
            || scheme.eq_ignore_ascii_case("https")
        {
            redact_query_tail(tail, &mut out);
            cursor = uri_end;
            search_from = uri_end;
        } else {
            cursor = rest_start + auth_end;
            search_from = cursor;
        }
    }

    out.push_str(&input[cursor..]);
    out
}

fn scheme_tail_redact_start(scheme: &str, rest: &str) -> Option<usize> {
    let auth_end = rest.find(['/', '?', '#'])?;
    let tail = &rest[auth_end..];
    if scheme.eq_ignore_ascii_case("srt")
        || scheme.eq_ignore_ascii_case("http")
        || scheme.eq_ignore_ascii_case("https")
    {
        return tail.find(['?', '#']).map(|q| auth_end + q + 1);
    }
    if scheme.eq_ignore_ascii_case("rtmp") || scheme.eq_ignore_ascii_case("rtmps") {
        if let Some(after_slash) = tail.strip_prefix('/') {
            let redact_after = match (after_slash.find('/'), after_slash.find(['?', '#'])) {
                (Some(s), Some(q)) => Some(s.min(q)),
                (Some(idx), None) | (None, Some(idx)) => Some(idx),
                (None, None) => None,
            };
            return redact_after.map(|idx| auth_end + 1 + idx + 1);
        }
        return tail.chars().next().map(|c| auth_end + c.len_utf8());
    }
    None
}

fn redact_query_tail(tail: &str, out: &mut String) {
    if let Some(q_idx) = tail.find(['?', '#']) {
        let secret_start = q_idx + 1;
        out.push_str(&tail[..secret_start]);
        if secret_start < tail.len() {
            out.push_str("<redacted>");
        }
    } else {
        out.push_str(tail);
    }
}

fn redact_rtmp_tail(tail: &str, out: &mut String) {
    if let Some(after_slash) = tail.strip_prefix('/') {
        let redact_after = match (after_slash.find('/'), after_slash.find(['?', '#'])) {
            (Some(slash_idx), Some(q_idx)) => Some(slash_idx.min(q_idx)),
            (Some(idx), None) | (None, Some(idx)) => Some(idx),
            (None, None) => None,
        };
        if let Some(idx) = redact_after {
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

#[cfg(test)]
mod tests {
    use super::*;
    use ffmpeg_next::sys;

    #[test]
    fn ffmpeg_log_level_parses_known_and_unknown_values() {
        assert_eq!(ffmpeg_log_level("quiet"), sys::AV_LOG_QUIET);
        assert_eq!(ffmpeg_log_level("PANIC"), sys::AV_LOG_PANIC);
        assert_eq!(ffmpeg_log_level("fatal"), sys::AV_LOG_FATAL);
        assert_eq!(ffmpeg_log_level("error"), sys::AV_LOG_ERROR);
        assert_eq!(ffmpeg_log_level("warn"), sys::AV_LOG_WARNING);
        assert_eq!(ffmpeg_log_level(" warning "), sys::AV_LOG_WARNING);
        assert_eq!(ffmpeg_log_level("info"), sys::AV_LOG_INFO);
        assert_eq!(ffmpeg_log_level("verbose"), sys::AV_LOG_VERBOSE);
        assert_eq!(ffmpeg_log_level("debug"), sys::AV_LOG_DEBUG);
        assert_eq!(ffmpeg_log_level("trace"), sys::AV_LOG_DEBUG);
        assert_eq!(ffmpeg_log_level("bogus"), sys::AV_LOG_ERROR);
    }

    #[test]
    fn ffmpeg_level_to_rust_maps_levels_and_masks_color_bits() {
        assert_eq!(ffmpeg_level_to_rust(sys::AV_LOG_QUIET), None);
        assert_eq!(
            ffmpeg_level_to_rust(sys::AV_LOG_PANIC),
            Some(log::Level::Error)
        );
        assert_eq!(
            ffmpeg_level_to_rust(sys::AV_LOG_FATAL),
            Some(log::Level::Error)
        );
        assert_eq!(
            ffmpeg_level_to_rust(sys::AV_LOG_ERROR),
            Some(log::Level::Error)
        );
        assert_eq!(
            ffmpeg_level_to_rust(sys::AV_LOG_WARNING),
            Some(log::Level::Warn)
        );
        assert_eq!(
            ffmpeg_level_to_rust(sys::AV_LOG_INFO),
            Some(log::Level::Info)
        );
        assert_eq!(
            ffmpeg_level_to_rust(sys::AV_LOG_VERBOSE),
            Some(log::Level::Debug)
        );
        assert_eq!(
            ffmpeg_level_to_rust(sys::AV_LOG_DEBUG),
            Some(log::Level::Debug)
        );
        assert_eq!(ffmpeg_level_to_rust(sys::AV_LOG_TRACE), None);

        let color_tagged_info = sys::AV_LOG_INFO | (0x21 << 8);
        assert_eq!(normalize_ffmpeg_level(color_tagged_info), sys::AV_LOG_INFO);
        assert_eq!(normalize_ffmpeg_level(sys::AV_LOG_QUIET), sys::AV_LOG_QUIET);
    }

    #[test]
    fn should_emit_ffmpeg_log_enforces_ffmpeg_and_rust_level_gates() {
        assert_eq!(
            should_emit_ffmpeg_log(sys::AV_LOG_ERROR, sys::AV_LOG_ERROR, log::LevelFilter::Info),
            Some(log::Level::Error)
        );
        assert_eq!(
            should_emit_ffmpeg_log(
                sys::AV_LOG_WARNING,
                sys::AV_LOG_ERROR,
                log::LevelFilter::Trace
            ),
            None
        );
        assert_eq!(
            should_emit_ffmpeg_log(sys::AV_LOG_INFO, sys::AV_LOG_DEBUG, log::LevelFilter::Warn),
            None
        );
        assert_eq!(
            should_emit_ffmpeg_log(sys::AV_LOG_ERROR, sys::AV_LOG_ERROR, log::LevelFilter::Off),
            None
        );
        assert_eq!(
            should_emit_ffmpeg_log(
                sys::AV_LOG_PANIC,
                sys::AV_LOG_QUIET,
                log::LevelFilter::Trace
            ),
            None
        );
    }

    #[test]
    fn prepare_ffmpeg_log_line_strips_newlines_ignores_blank_and_scrubs_secrets() {
        assert_eq!(prepare_ffmpeg_log_line(""), None);
        assert_eq!(prepare_ffmpeg_log_line("   \r\n"), None);

        let plain = prepare_ffmpeg_log_line("[h264 @ 0x1] decode error\r\n").unwrap();
        assert!(matches!(plain, Cow::Borrowed("[h264 @ 0x1] decode error")));

        assert_eq!(
            prepare_ffmpeg_log_line("Failed to open 'rtsp://admin:s3cr3t@10.0.0.5:554/live'\n")
                .as_deref(),
            Some("Failed to open 'rtsp://<redacted>@10.0.0.5:554/live'")
        );
        assert_eq!(
            prepare_ffmpeg_log_line("Auth user:p@ss failed on https://user:p@ss@host.example/a\n")
                .as_deref(),
            Some("Auth user:p@ss failed on https://<redacted>@host.example/a")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "Opening http://user:secret@host.example/path?token=xyz&sig=123\n"
            )
            .as_deref(),
            Some("Opening http://<redacted>@host.example/path?<redacted>")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "Opening https://user:secret@host.example/path?token=xyz#frag\n"
            )
            .as_deref(),
            Some("Opening https://<redacted>@host.example/path?<redacted>")
        );
        assert_eq!(
            prepare_ffmpeg_log_line("Connecting to rtmp://live.example.com/app/sk_live_98765\n")
                .as_deref(),
            Some("Connecting to rtmp://live.example.com/app/<redacted>")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "Error writing rtmps://user:pass@a.rtmp.youtube.com/live2/xxxx-yyyy?token=z\n"
            )
            .as_deref(),
            Some("Error writing rtmps://<redacted>@a.rtmp.youtube.com/live2/<redacted>")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "[srt @ 0x1] Connection to srt://ingest.example.com:9000?streamid=live&passphrase=topsecret failed\n"
            )
            .as_deref(),
            Some("[srt @ 0x1] Connection to srt://ingest.example.com:9000?<redacted> failed")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "[srt @ 0x1] srt://host:9000?streamid=https://example.com/live&passphrase=SECRET\n"
            )
            .as_deref(),
            Some("[srt @ 0x1] srt://host:9000?<redacted>")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "[srt @ 0x1] srt://host:9000;rtsp://user:pass@cam/live?subtype=0\n"
            )
            .as_deref(),
            Some("[srt @ 0x1] srt://host:9000;rtsp://<redacted>@cam/live?subtype=0")
        );
        assert_eq!(
            prepare_ffmpeg_log_line("[rtmp @ 0x1] rtmp://host/app;rtsp://user:pass@cam/live\n")
                .as_deref(),
            Some("[rtmp @ 0x1] rtmp://host/app;rtsp://<redacted>@cam/live")
        );
        assert_eq!(
            prepare_ffmpeg_log_line("[srt @ 0x1] srt://ingest.example.com:9000\n").as_deref(),
            Some("[srt @ 0x1] srt://ingest.example.com:9000")
        );
        assert_eq!(
            prepare_ffmpeg_log_line("rtmp://live.example.com/app\n").as_deref(),
            Some("rtmp://live.example.com/app")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "inputs: rtsp://u1:p1@cam1/s;rtsp://u2:p2@cam2/s -> rtmp://h/app/key\n"
            )
            .as_deref(),
            Some(
                "inputs: rtsp://<redacted>@cam1/s;rtsp://<redacted>@cam2/s -> rtmp://h/app/<redacted>"
            )
        );
    }

    #[test]
    fn prepare_ffmpeg_log_line_scrubs_verbose_rtmp_keys_and_rtsp_auth_headers() {
        assert_eq!(
            prepare_ffmpeg_log_line("[rtmp @ 0x1234] Publishing live_999_secret\n").as_deref(),
            Some("[rtmp @ 0x1234] Publishing <redacted>")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "[rtmp @ 0x1234] Sending publish command for 'live_999_secret'\n"
            )
            .as_deref(),
            Some("[rtmp @ 0x1234] Sending publish command for <redacted>")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "[http @ 0x1234] header='Set-Cookie: sid=topsecret; HttpOnly'\n"
            )
            .as_deref(),
            Some("[http @ 0x1234] header='Set-Cookie: <redacted>'")
        );
        assert_eq!(
            prepare_ffmpeg_log_line("[rtsp @ 0x1234] line='Authorization: Basic YWRtaW46cHc='\n")
                .as_deref(),
            Some("[rtsp @ 0x1234] line='Authorization: <redacted>'")
        );
        assert_eq!(
            prepare_ffmpeg_log_line("[rtmp @ 0x1234] playpath = live_999_secret\n").as_deref(),
            Some("[rtmp @ 0x1234] playpath = <redacted>")
        );
        assert_eq!(
            prepare_ffmpeg_log_line(
                "[rtmp @ 0x1234] Proto = rtmp, path = /live2/SECRET_KEY, app = live2?slist=a,b&token=SECRET_APP, fname = SECRET_KEY\n"
            )
            .as_deref(),
            Some(
                "[rtmp @ 0x1234] Proto = rtmp, path = /live2/<redacted>, app = live2?<redacted>, fname = <redacted>"
            )
        );
        let rtsp_trace = "[rtsp @ 0x5678] Sending:\n\
DESCRIBE rtsp://admin:pw@192.0.2.10:554/stream RTSP/1.0\r\n\
CSeq: 2\r\n\
Authorization: Basic YWRtaW46cHc=\r\n\
Proxy-Authorization: Digest username=\"admin\", response=\"deadbeef\"\r\n";
        let scrubbed = prepare_ffmpeg_log_line(rtsp_trace).unwrap();
        assert!(!scrubbed.contains("admin:pw"), "{scrubbed}");
        assert!(!scrubbed.contains("YWRtaW46cHc"), "{scrubbed}");
        assert!(!scrubbed.contains("deadbeef"), "{scrubbed}");
        assert!(
            scrubbed.contains("DESCRIBE rtsp://<redacted>@192.0.2.10:554/stream RTSP/1.0"),
            "{scrubbed}"
        );
        assert!(scrubbed.contains("Authorization: <redacted>"), "{scrubbed}");
        assert!(
            scrubbed.contains("Proxy-Authorization: <redacted>"),
            "{scrubbed}"
        );
    }

    #[test]
    fn ffmpeg_line_buffer_assembles_partial_chunks_and_drops_truncated_lines() {
        let mut buf = FfmpegLineBuffer::default();
        assert_eq!(
            buf.push_chunk("[rtsp @ 0x1] Opening rtsp://admin:sec", false, false),
            None
        );
        let full = buf
            .push_chunk("ret@192.0.2.1/live\n", false, true)
            .expect("completed chunk emits assembled line");
        assert_eq!(
            prepare_ffmpeg_log_line(&full).as_deref(),
            Some("[rtsp @ 0x1] Opening rtsp://<redacted>@192.0.2.1/live")
        );

        // Truncated lines are never emitted half-redacted.
        assert_eq!(
            buf.push_chunk("[rtsp @ 0x1] rtsp://admin:secret_no_at", true, true)
                .as_deref(),
            Some(TRUNCATED_FFMPEG_LINE_NOTICE)
        );
        // Multi-chunk truncated line suppresses until the terminating chunk.
        assert_eq!(buf.push_chunk("partial truncated start", true, false), None);
        assert_eq!(
            buf.push_chunk("tail\n", false, true).as_deref(),
            Some(TRUNCATED_FFMPEG_LINE_NOTICE)
        );
    }

    #[test]
    fn av_log_callback_bridges_and_scrubs_ffmpeg_messages() {
        use std::sync::Mutex;

        struct CaptureLogger;
        static CAPTURED: Mutex<Vec<(log::Level, String)>> = Mutex::new(Vec::new());

        impl log::Log for CaptureLogger {
            fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
                metadata.target() == "ffmpeg"
            }

            fn log(&self, record: &log::Record<'_>) {
                if record.target() == "ffmpeg" {
                    CAPTURED
                        .lock()
                        .unwrap()
                        .push((record.level(), record.args().to_string()));
                }
            }

            fn flush(&self) {}
        }

        static LOGGER: CaptureLogger = CaptureLogger;
        let _ = log::set_logger(&LOGGER);
        log::set_max_level(log::LevelFilter::Error);
        init();

        if FFMPEG_LOG_LEVEL.load(Ordering::Relaxed) < sys::AV_LOG_ERROR {
            return;
        }

        CAPTURED.lock().unwrap().clear();
        // SAFETY: Valid NUL-terminated format string and matching C arguments.
        unsafe {
            sys::av_log(
                std::ptr::null_mut(),
                sys::AV_LOG_INFO,
                c"filtered info %d\n".as_ptr(),
                1 as c_int,
            );
            sys::av_log(
                std::ptr::null_mut(),
                sys::AV_LOG_ERROR,
                c"bridge check %s (%d)\n".as_ptr(),
                c"rtsp://admin:topsecret@192.0.2.1/cam".as_ptr(),
                7 as c_int,
            );
        }

        let captured = CAPTURED.lock().unwrap();
        assert!(
            captured
                .iter()
                .all(|(_, msg)| !msg.contains("filtered info")),
            "info message should have been filtered: {captured:?}"
        );
        assert!(
            captured.iter().any(|(lvl, msg)| {
                *lvl == log::Level::Error
                    && msg == "bridge check rtsp://<redacted>@192.0.2.1/cam (7)"
            }),
            "expected scrubbed bridged error line, got: {captured:?}"
        );
    }

    #[test]
    fn redact_uris_is_linear_on_many_trailing_delimiters_and_chained_schemes() {
        // Unbalanced trailing delimiters are trimmed while balanced pairs stay intact.
        assert_eq!(
            redact_uris("(http://u:p@host/path(a)?secret=1))"),
            "(http://<redacted>@host/path(a)?<redacted>))"
        );
        assert_eq!(
            redact_uris("[https://u:p@host/p[0]?k=v]]"),
            "[https://<redacted>@host/p[0]?<redacted>]]"
        );
        assert_eq!(
            redact_uris("{srt://host:9000?pass=abc}}"),
            "{srt://host:9000?<redacted>}}"
        );

        // Large trailing-delimiter runs and chained schemes must complete in linear time.
        for delim in [")", "]", "}"] {
            let tail = delim.repeat(20_000);
            let input = format!("http://u:p@a/b?tok=secret{tail}");
            let expected = format!("http://<redacted>@a/b?<redacted>{tail}");
            assert_eq!(redact_uris(&input), expected);
        }

        let chained_non_redacted = "a://b".repeat(5_000);
        assert_eq!(redact_uris(&chained_non_redacted), chained_non_redacted);

        let chained_http = "http://u:p@h".repeat(5_000);
        assert_eq!(
            redact_uris(&chained_http),
            "http://<redacted>@h".repeat(5_000)
        );
    }
}
