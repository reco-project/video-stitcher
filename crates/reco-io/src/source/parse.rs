//! Parsing and validation for [`super::SourceSpec`], [`super::FileInput`],
//! RTSP URLs, and rational frame rates.

use std::path::PathBuf;

use super::{FileInput, RtspConfig, RtspInput, SourceSpec, SourceSpecError};

/// Extract an RFC 3986 URI scheme (`scheme://...`) when present.
///
/// Requires at least two characters before `"://"` so single-letter Windows
/// drive prefixes (`C:\...`, `C:/...`) are never classified as URL schemes.
pub(crate) fn extract_scheme(raw: &str) -> Option<&str> {
    let idx = raw.find("://")?;
    if idx < 2 {
        return None;
    }
    let scheme = &raw[..idx];
    let bytes = scheme.as_bytes();
    if !bytes[0].is_ascii_alphabetic() {
        return None;
    }
    if bytes[1..]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        Some(scheme)
    } else {
        None
    }
}

/// Validate an RTSP input URL without ever echoing credentials in errors.
///
/// Only `rtsp://` over TCP is supported. Rejects other URI schemes, empty
/// authorities, ASCII whitespace, NUL bytes, and ASCII control characters.
pub fn validate_rtsp_url(url: &str) -> Result<(), SourceSpecError> {
    if let Some(scheme) = extract_scheme(url)
        && !scheme.eq_ignore_ascii_case("rtsp")
    {
        return Err(SourceSpecError::UnsupportedScheme {
            scheme: scheme.to_ascii_lowercase(),
        });
    }
    if !url.starts_with("rtsp://")
        || url.len() <= "rtsp://".len()
        || url
            .bytes()
            .any(|b| b == 0 || b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(SourceSpecError::InvalidRtspUrl);
    }
    Ok(())
}

/// Validate a positive, representable rational frame rate `(numerator, denominator)`.
pub fn validate_fps_rational(fps: (u32, u32)) -> Result<(), SourceSpecError> {
    let (num, den) = fps;
    if num == 0
        || den == 0
        || num > i32::MAX as u32
        || den > i32::MAX as u32
        || u64::from(num) > 1_000_000 * u64::from(den)
    {
        return Err(SourceSpecError::InvalidFps);
    }
    Ok(())
}

/// Parse a positive rational frame rate such as `"30"` or `"30000/1001"`.
pub fn parse_fps_rational(raw: &str) -> Result<(u32, u32), SourceSpecError> {
    let trimmed = raw.trim();
    let (num_str, den_str) = trimmed.split_once('/').unwrap_or((trimmed, "1"));
    let num = num_str
        .parse::<u32>()
        .map_err(|_| SourceSpecError::InvalidFps)?;
    let den = den_str
        .parse::<u32>()
        .map_err(|_| SourceSpecError::InvalidFps)?;
    validate_fps_rational((num, den))?;
    Ok((num, den))
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    debug_assert!(prefix.is_ascii());
    let head = s.as_bytes().get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix.as_bytes())
        .then(|| &s[prefix.len()..])
}

/// Normalize a single trimmed file path segment, expanding local `file://` or
/// FFmpeg `file:` prefixes into plain local [`PathBuf`]s.
fn normalize_file_segment(segment: &str) -> Result<PathBuf, SourceSpecError> {
    if segment.is_empty() {
        return Err(SourceSpecError::EmptyInput);
    }
    if segment.bytes().any(|b| b == 0 || b.is_ascii_control()) {
        return Err(SourceSpecError::InvalidFilePath);
    }
    if let Some(scheme) = extract_scheme(segment) {
        if scheme.eq_ignore_ascii_case("file") {
            let rest = &segment[scheme.len() + "://".len()..];
            let local = if let Some(path) = rest.strip_prefix("localhost/") {
                format!("/{path}")
            } else if rest.starts_with('/') {
                rest.to_string()
            } else {
                return Err(SourceSpecError::InvalidFileUrl);
            };
            // On Windows, `file:///C:/path` yields `/C:/path`; strip the leading slash.
            let local = strip_windows_file_url_slash(&local);
            if local.is_empty() || local == "/" {
                return Err(SourceSpecError::InvalidFileUrl);
            }
            return Ok(PathBuf::from(local));
        }
        if scheme.eq_ignore_ascii_case("rtsp") {
            return Err(SourceSpecError::MixedInputKinds);
        }
        return Err(SourceSpecError::UnsupportedScheme {
            scheme: scheme.to_ascii_lowercase(),
        });
    }
    // FFmpeg's `file:/path` or `file:relative.mp4` syntax (4-char prefix never
    // collides with single-letter Windows drive prefixes like `C:\...`).
    if let Some(rest) = strip_ascii_prefix_ignore_case(segment, "file:") {
        if rest.is_empty() {
            return Err(SourceSpecError::InvalidFileUrl);
        }
        return Ok(PathBuf::from(rest));
    }
    Ok(PathBuf::from(segment))
}

fn strip_windows_file_url_slash(path: &str) -> &str {
    let bytes = path.as_bytes();
    if bytes.len() >= 4
        && bytes[0] == b'/'
        && bytes[1].is_ascii_alphabetic()
        && bytes[2] == b':'
        && (bytes[3] == b'/' || bytes[3] == b'\\')
    {
        &path[1..]
    } else {
        path
    }
}

/// Parse a single path or `;`-delimited clip chain into a [`FileInput`].
pub(crate) fn parse_file_input(raw: &str) -> Result<FileInput, SourceSpecError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SourceSpecError::EmptyInput);
    }
    let mut segments = Vec::new();
    for part in trimmed.split(';') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        segments.push(normalize_file_segment(part)?);
    }
    FileInput::from_segments(segments)
}

/// Parse one camera input string into a mono [`SourceSpec`].
pub(crate) fn parse_single_spec(raw: &str) -> Result<SourceSpec, SourceSpecError> {
    parse_inputs(&[raw])
}

/// Parse one or more camera input strings into a unified [`SourceSpec`].
///
/// Rejects empty input lists, mixed file and network inputs, unsupported URI
/// schemes, invalid RTSP URLs, and empty/malformed file chains.
pub(crate) fn parse_inputs<S: AsRef<str>>(raw: &[S]) -> Result<SourceSpec, SourceSpecError> {
    if raw.is_empty() {
        return Err(SourceSpecError::EmptyInput);
    }

    let mut saw_rtsp = false;
    let mut saw_file = false;
    let mut rtsp_inputs = Vec::new();
    let mut file_inputs = Vec::new();

    for entry in raw {
        let trimmed = entry.as_ref().trim();
        if trimmed.is_empty() {
            return Err(SourceSpecError::EmptyInput);
        }
        if let Some(scheme) = extract_scheme(trimmed) {
            if scheme.eq_ignore_ascii_case("rtsp") {
                validate_rtsp_url(trimmed)?;
                saw_rtsp = true;
                rtsp_inputs.push(RtspInput::new(trimmed, 0));
                continue;
            }
            if !scheme.eq_ignore_ascii_case("file") {
                return Err(SourceSpecError::UnsupportedScheme {
                    scheme: scheme.to_ascii_lowercase(),
                });
            }
        }
        saw_file = true;
        file_inputs.push(parse_file_input(trimmed)?);
    }

    if saw_rtsp && saw_file {
        return Err(SourceSpecError::MixedInputKinds);
    }

    if saw_rtsp {
        SourceSpec::rtsp(rtsp_inputs, RtspConfig::default())
    } else {
        SourceSpec::files(file_inputs)
    }
}
