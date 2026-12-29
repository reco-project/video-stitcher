//! Shared YOLO class-name metadata parsers (ONNX and CoreML `.mlmodelc`).

#[cfg(any(
    all(feature = "coreml", any(target_os = "macos", target_os = "ios")),
    test
))]
use std::path::Path;

/// Maximum class count accepted when building a dense label vector.
///
/// Model metadata (`names`) is user-supplied. A crafted entry like
/// `{9999999999: 'ball'}` would drive a multi-GB `Vec::with_capacity` and a
/// matching loop. Cap the dense index at a generous ceiling — realistic models
/// top out at ~1200 classes (LVIS); 10_000 leaves comfortable headroom while
/// rejecting the OOM primitive.
const MAX_CLASS_COUNT: usize = 10_000;

/// Maximum metadata payload size accepted before JSON/dict parsing (1 MiB).
///
/// Typical ONNX `names` strings and CoreML `metadata.json` files are a few KiB;
/// capping before deserialization bounds memory on untrusted model metadata.
const MAX_METADATA_BYTES: u64 = 1024 * 1024;

/// Maximum spatial dimension accepted from model `imgsz` metadata.
#[cfg(any(feature = "ort", test))]
const MAX_IMGSZ_DIM: u32 = 16_384;

/// Parse Ultralytics-style `imgsz` metadata (`"[H, W]"` or `"S"`) into `(width, height)`.
#[cfg(any(feature = "ort", test))]
pub(crate) fn parse_imgsz_string(raw: &str) -> Option<(u32, u32)> {
    let s = raw.trim();
    if s.is_empty() || s.len() > 64 {
        return None;
    }
    if let Ok(side) = s.parse::<u32>() {
        return (side > 0 && side <= MAX_IMGSZ_DIM).then_some((side, side));
    }
    let inner = s
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .or_else(|| s.strip_prefix('(').and_then(|rest| rest.strip_suffix(')')))?;
    let mut parts = inner.split(',').map(str::trim).filter(|p| !p.is_empty());
    let h = parts.next()?.parse::<u32>().ok()?;
    let w = match parts.next() {
        Some(raw_w) => raw_w.parse::<u32>().ok()?,
        None => h,
    };
    if parts.next().is_some() || w == 0 || h == 0 || w > MAX_IMGSZ_DIM || h > MAX_IMGSZ_DIM {
        return None;
    }
    Some((w, h))
}

/// Parse a Python/JSON boolean metadata string (`"True"`, `"false"`, `"1"`, `"0"`).
#[cfg(any(feature = "ort", test))]
pub(crate) fn parse_bool_string(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

/// Split a comma-separated Python literal body outside single/double quotes.
///
/// Allows an optional trailing comma, rejects unclosed quotes and empty middle
/// items.
fn split_quoted_csv(inner: &str) -> Option<Vec<&str>> {
    let mut items = Vec::new();
    let mut start = 0;
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for (byte_idx, ch) in inner.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
        } else {
            match ch {
                '\'' | '"' => quote = Some(ch),
                ',' => {
                    let piece = inner[start..byte_idx].trim();
                    if piece.is_empty() || items.len() >= MAX_CLASS_COUNT {
                        return None;
                    }
                    items.push(piece);
                    start = byte_idx + 1;
                }
                _ => {}
            }
        }
    }

    if quote.is_some() || escaped {
        return None;
    }

    let tail = inner[start..].trim();
    if !tail.is_empty() {
        if items.len() >= MAX_CLASS_COUNT {
            return None;
        }
        items.push(tail);
    }

    (!items.is_empty()).then_some(items)
}

/// Unquote a single- or double-quoted Python string literal, rejecting empty
/// labels and unclosed or mismatched delimiters.
fn unquote_python_label(raw: &str) -> Option<String> {
    let s = raw.trim();
    let quote = s.chars().next().filter(|&c| c == '\'' || c == '"')?;
    let body = s.strip_prefix(quote)?.strip_suffix(quote)?;

    let mut out = String::with_capacity(body.len());
    let mut chars = body.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            let next = chars.next()?;
            out.push(next);
        } else if ch == quote {
            return None;
        } else {
            out.push(ch);
        }
    }

    (!out.is_empty()).then_some(out)
}

/// Build a dense label vector from `(class_id, name)` entries.
///
/// Enforces `MAX_CLASS_COUNT` before resizing, uses last-write-wins for
/// duplicate indices (matching Python dicts and JSON objects), and fills gaps
/// with `class_{i}`.
fn build_dense_labels(
    entries: impl IntoIterator<Item = Option<(usize, String)>>,
) -> Option<Vec<String>> {
    let mut slots: Vec<Option<String>> = Vec::new();
    for entry in entries {
        let (idx, name) = entry?;
        if name.is_empty() {
            return None;
        }
        if idx >= MAX_CLASS_COUNT {
            log::warn!(
                "model class names: class index {idx} exceeds cap {MAX_CLASS_COUNT}; \
                 refusing to build dense label vector (possible malicious model metadata)"
            );
            return None;
        }
        if idx >= slots.len() {
            slots.resize(idx + 1, None);
        }
        slots[idx] = Some(name);
    }

    if slots.is_empty() {
        return None;
    }

    let result: Vec<String> = slots
        .into_iter()
        .enumerate()
        .map(|(i, label)| label.unwrap_or_else(|| format!("class_{i}")))
        .collect();

    log::info!(
        "Auto-detected {} class labels from model metadata",
        result.len()
    );
    Some(result)
}

/// Pure string parser for Ultralytics-style `names` metadata.
///
/// Handles Python-dict strings like `"{0: 'person', 1: 'bicycle', 2: 'car'}"`
/// as well as JSON object strings like `"{\"0\": \"ball\", \"1\": \"person\"}"`.
/// Extracted so the OOM guard can be exercised without spinning up a runtime.
pub(crate) fn parse_names_dict_string(names_str: &str) -> Option<Vec<String>> {
    if names_str.len() as u64 > MAX_METADATA_BYTES {
        log::warn!(
            "model class names: metadata string exceeds {MAX_METADATA_BYTES} bytes; ignoring"
        );
        return None;
    }
    let trimmed = names_str.trim();
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return parse_names_json_object(&map);
    }

    let inner = trimmed.strip_prefix('{')?.strip_suffix('}')?.trim();
    if inner.is_empty() {
        return None;
    }

    let entries = split_quoted_csv(inner)?;
    build_dense_labels(entries.into_iter().map(|entry| {
        let (idx_str, name_str) = entry.split_once(':')?;
        let idx = idx_str
            .trim()
            .trim_matches('\'')
            .trim_matches('"')
            .parse::<usize>()
            .ok()?;
        let name = unquote_python_label(name_str)?;
        Some((idx, name))
    }))
}

fn parse_names_json_object(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Option<Vec<String>> {
    if map.is_empty() {
        return None;
    }
    build_dense_labels(map.iter().map(|(k, v)| {
        let idx = k.trim().parse::<usize>().ok()?;
        let name = v.as_str()?.to_string();
        Some((idx, name))
    }))
}

#[cfg(any(
    all(feature = "coreml", any(target_os = "macos", target_os = "ios")),
    test
))]
fn parse_python_list_string(names_str: &str) -> Option<Vec<String>> {
    let inner = names_str
        .trim()
        .strip_prefix('[')?
        .strip_suffix(']')?
        .trim();
    if inner.is_empty() {
        return None;
    }

    let entries = split_quoted_csv(inner)?;
    if entries.len() > MAX_CLASS_COUNT {
        return None;
    }
    let labels: Option<Vec<String>> = entries.into_iter().map(unquote_python_label).collect();
    let labels = labels?;
    log::info!(
        "Auto-detected {} class labels from model metadata",
        labels.len()
    );
    Some(labels)
}

#[cfg(any(
    all(feature = "coreml", any(target_os = "macos", target_os = "ios")),
    test
))]
fn parse_names_json_value(value: &serde_json::Value) -> Option<Vec<String>> {
    match value {
        serde_json::Value::String(s) => serde_json::from_str::<serde_json::Value>(s)
            .ok()
            .and_then(|parsed| match parsed {
                serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
                    parse_names_json_value(&parsed)
                }
                _ => None,
            })
            .or_else(|| parse_names_dict_string(s))
            .or_else(|| parse_python_list_string(s)),
        serde_json::Value::Array(items) => {
            if items.is_empty() || items.len() > MAX_CLASS_COUNT {
                return None;
            }
            let labels: Option<Vec<String>> = items
                .iter()
                .map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string))
                .collect();
            let labels = labels?;
            log::info!(
                "Auto-detected {} class labels from model metadata",
                labels.len()
            );
            Some(labels)
        }
        serde_json::Value::Object(map) => parse_names_json_object(map),
        _ => None,
    }
}

/// Parse class names from the JSON contents of a compiled CoreML `.mlmodelc/metadata.json`.
///
/// CoreML's `coremlcompiler` emits a top-level JSON array of model metadata objects
/// (`[{"userDefinedMetadata": {"names": "{0: 'ball', 1: 'person'}"}, ...}]`).
/// Also accepts a top-level JSON object and both dict and list forms for `names`.
#[cfg(any(
    all(feature = "coreml", any(target_os = "macos", target_os = "ios")),
    test
))]
fn parse_coreml_metadata_json(text: &str) -> Option<Vec<String>> {
    let root: serde_json::Value = serde_json::from_str(text).ok()?;
    let extract = |obj: &serde_json::Value| {
        obj.get("userDefinedMetadata")?
            .get("names")
            .and_then(parse_names_json_value)
            .filter(|names| !names.is_empty())
    };
    match &root {
        serde_json::Value::Array(entries) => entries.iter().find_map(extract),
        serde_json::Value::Object(_) => extract(&root),
        _ => None,
    }
}

/// Read class names from a compiled CoreML `.mlmodelc` bundle's `metadata.json`.
///
/// Looks for `userDefinedMetadata.names` (Ultralytics dict or list format).
/// Returns `None` if `metadata.json` is missing, exceeds [`MAX_METADATA_BYTES`],
/// is unreadable, or carries no valid `names`.
#[cfg(any(
    all(feature = "coreml", any(target_os = "macos", target_os = "ios")),
    test
))]
pub(crate) fn coreml_metadata_names(bundle_path: &Path) -> Option<Vec<String>> {
    use std::io::Read;

    let file = std::fs::File::open(bundle_path.join("metadata.json")).ok()?;
    let mut text = String::new();
    file.take(MAX_METADATA_BYTES + 1)
        .read_to_string(&mut text)
        .ok()?;
    if text.len() as u64 > MAX_METADATA_BYTES {
        log::warn!("CoreML metadata.json exceeds {MAX_METADATA_BYTES} bytes; ignoring class names");
        return None;
    }
    parse_coreml_metadata_json(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_names_dict_string_valid_and_gap_filling() {
        assert_eq!(
            parse_names_dict_string("{0: 'person', 1: 'bicycle', 2: 'car'}").unwrap(),
            vec!["person", "bicycle", "car"]
        );
        assert_eq!(
            parse_names_dict_string("{0: 'ball', 3: 'goal',}").unwrap(),
            vec!["ball", "class_1", "class_2", "goal"]
        );
        // Commas and colons inside quoted labels must not split entries.
        assert_eq!(
            parse_names_dict_string("{0: 'base, 1: person', 1: 'goal'}").unwrap(),
            vec!["base, 1: person", "goal"]
        );
        // Escaped quotes inside labels and last-write-wins duplicates.
        assert_eq!(
            parse_names_dict_string(r"{0: 'ref\'s ball', 0: 'ball', 1: 'person'}").unwrap(),
            vec!["ball", "person"]
        );
        assert_eq!(
            parse_names_dict_string(r"{0: 'ref\'s ball'}").unwrap(),
            vec!["ref's ball"]
        );
        let just_below = MAX_CLASS_COUNT - 1;
        let labels = parse_names_dict_string(&format!("{{0: 'a', {just_below}: 'b'}}")).unwrap();
        assert_eq!(labels.len(), MAX_CLASS_COUNT);
        assert_eq!(labels[0], "a");
        assert_eq!(labels[just_below], "b");
    }

    #[test]
    fn parse_names_dict_string_rejects_malformed_and_oversized_indices() {
        let at_cap = format!("{{{MAX_CLASS_COUNT}: 'class'}}");
        for input in [
            "{}",
            "{0: }",
            "{0: ''}",
            "{0: 'unclosed}",
            "{0: 'ball', , 1: 'person'}",
            "[0: 'x']",
            "random garbage",
            "{9999999999: 'ball'}",
            at_cap.as_str(),
        ] {
            assert!(
                parse_names_dict_string(input).is_none(),
                "expected None for {input}"
            );
        }
    }

    #[test]
    fn coreml_metadata_parses_ultralytics_dict_in_array_and_object_roots() {
        // Real coremlcompiler metadata.json shape (top-level array).
        let array_json = r#"[
            {
                "metadataOutputVersion": "3.0",
                "userDefinedMetadata": {
                    "com.github.apple.coremltools.version": "9.0",
                    "names": "{0: 'ball', 1: 'person'}"
                }
            }
        ]"#;
        assert_eq!(
            parse_coreml_metadata_json(array_json).unwrap(),
            vec!["ball", "person"]
        );

        // Top-level object with double-quoted JSON dict string (escaped quotes).
        let object_json = r#"{
            "userDefinedMetadata": {
                "names": "{\"0\": \"ball\", \"1\": \"person\"}"
            }
        }"#;
        assert_eq!(
            parse_coreml_metadata_json(object_json).unwrap(),
            vec!["ball", "person"]
        );
    }

    #[test]
    fn coreml_metadata_parses_list_and_structured_json_forms() {
        let json_list_str = r#"[{"userDefinedMetadata": {"names": "[\"ball\", \"person\"]"}}]"#;
        assert_eq!(
            parse_coreml_metadata_json(json_list_str).unwrap(),
            vec!["ball", "person"]
        );

        let py_list_str = r#"[{"userDefinedMetadata": {"names": "['ball', 'person',]"}}]"#;
        assert_eq!(
            parse_coreml_metadata_json(py_list_str).unwrap(),
            vec!["ball", "person"]
        );

        let direct_array = r#"[{"userDefinedMetadata": {"names": ["ball", "person"]}}]"#;
        assert_eq!(
            parse_coreml_metadata_json(direct_array).unwrap(),
            vec!["ball", "person"]
        );

        let direct_object = r#"[{"userDefinedMetadata": {"names": {"0": "ball", "2": "person"}}}]"#;
        assert_eq!(
            parse_coreml_metadata_json(direct_object).unwrap(),
            vec!["ball", "class_1", "person"]
        );
    }

    #[test]
    fn coreml_metadata_ignores_unrelated_names_keys_and_handles_missing_or_invalid() {
        // An unrelated `"names"` key outside `userDefinedMetadata` must not match.
        let wrong_section = r#"[{"names": "{0: 'wrong'}", "userDefinedMetadata": {}}]"#;
        assert!(parse_coreml_metadata_json(wrong_section).is_none());

        for bad in [
            "",
            "not json",
            "[]",
            r#"[{"userDefinedMetadata": {}}]"#,
            r#"[{"userDefinedMetadata": {"names": ""}}]"#,
            r#"[{"userDefinedMetadata": {"names": "{}"}}]"#,
            r#"[{"userDefinedMetadata": {"names": "{0: }"}}]"#,
            r#"[{"userDefinedMetadata": {"names": "[]"}}]"#,
            r#"[{"userDefinedMetadata": {"names": ["", "person"]}}]"#,
            r#"[{"userDefinedMetadata": {"names": "[0: 'x']"}}]"#,
            r#"[{"userDefinedMetadata": {"names": "{999999999: 'ball'}"}}]"#,
            r#"[{"userDefinedMetadata": {"names": {"999999999": "ball"}}}]"#,
        ] {
            assert!(
                parse_coreml_metadata_json(bad).is_none(),
                "expected None for {bad}"
            );
        }
    }

    #[test]
    fn coreml_metadata_names_reads_bundle_directory_and_enforces_size_cap() {
        let dir = tempfile::tempdir().unwrap();
        assert!(coreml_metadata_names(dir.path()).is_none());

        std::fs::write(
            dir.path().join("metadata.json"),
            r#"[{"userDefinedMetadata": {"names": "{0: 'ball', 1: 'person'}"}}]"#,
        )
        .unwrap();
        assert_eq!(
            coreml_metadata_names(dir.path()).unwrap(),
            vec!["ball", "person"]
        );

        let oversized = vec![b' '; (MAX_METADATA_BYTES + 1) as usize];
        std::fs::write(dir.path().join("metadata.json"), oversized).unwrap();
        assert!(coreml_metadata_names(dir.path()).is_none());
    }

    #[test]
    fn imgsz_and_bool_metadata_parsers_handle_rectangular_square_and_invalid_inputs() {
        assert_eq!(parse_imgsz_string("[256, 768]"), Some((768, 256)));
        assert_eq!(parse_imgsz_string("(640, 640)"), Some((640, 640)));
        assert_eq!(parse_imgsz_string("640"), Some((640, 640)));
        assert_eq!(parse_imgsz_string("[320]"), Some((320, 320)));
        for bad in ["", "0", "[0, 640]", "[256, 99999]", "[256, 768, 3]", "abc"] {
            assert_eq!(parse_imgsz_string(bad), None, "expected None for {bad}");
        }
        assert_eq!(parse_bool_string("True"), Some(true));
        assert_eq!(parse_bool_string("false"), Some(false));
        assert_eq!(parse_bool_string("1"), Some(true));
        assert_eq!(parse_bool_string("0"), Some(false));
        assert_eq!(parse_bool_string("maybe"), None);
    }
}
