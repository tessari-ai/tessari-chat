//! dsh `read`, `write` and `edit` semantics over resolved in-sandbox paths.

use std::path::Path;

use serde_json::Value;

const READ_LIMIT_MAX: u64 = 2_000;
const READ_MAX_LINE_LENGTH: usize = 2_000;
const READ_MAX_BYTES: u64 = 50 * 1024;
const MAX_PLAIN_READ_BYTES: u64 = 2 * 1024 * 1024;

fn positive_int(args: &Value, key: &str, default: u64) -> Result<u64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => match v.as_u64() {
            Some(n) if n >= 1 => Ok(n),
            _ => Err(format!("{key} must be a positive integer")),
        },
    }
}

fn utf8_file(path: &Path, max_bytes: u64) -> Result<String, String> {
    if !path.is_file() {
        return Err(format!("not a regular file: {}", path.display()));
    }
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > max_bytes {
        return Err(format!(
            "file is too large to read whole ({size} bytes, cap {max_bytes}): {}",
            path.display()
        ));
    }
    std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read \"{}\" as UTF-8 text: {e}", path.display()))
}

/// dsh `read`: `<path>/<type>/<content>` envelope, 1-based numbered lines and window footers.
pub fn read(path: &Path, args: &Value) -> Result<String, String> {
    let offset = positive_int(args, "offset", 1)?;
    let limit = positive_int(args, "limit", READ_LIMIT_MAX)?;
    if limit > READ_LIMIT_MAX {
        return Err(format!(
            "limit must be less than or equal to {READ_LIMIT_MAX}"
        ));
    }
    let limit_usize = usize::try_from(limit).unwrap_or(2000);
    let display = path.display().to_string();
    let content = utf8_file(path, 64 * 1024 * 1024)?;

    let mut selected: Vec<(u64, String)> = Vec::new();
    let mut total_lines: u64 = 0;
    let mut output_bytes: u64 = 0;
    let mut truncated_by_bytes = false;

    for raw in content.split_terminator('\n') {
        total_lines = total_lines.saturating_add(1);
        if truncated_by_bytes || total_lines < offset || selected.len() >= limit_usize {
            continue;
        }
        let stripped = raw.strip_suffix('\r').unwrap_or(raw);
        let mut chars = stripped.chars();
        let head: String = chars.by_ref().take(READ_MAX_LINE_LENGTH).collect();
        let text = if chars.next().is_some() {
            format!("{head}... (line truncated to {READ_MAX_LINE_LENGTH} chars)")
        } else {
            head
        };
        let line_bytes = u64::try_from(text.len())
            .unwrap_or(u64::MAX)
            .saturating_add(if selected.is_empty() { 0 } else { 1 });
        if output_bytes.saturating_add(line_bytes) > READ_MAX_BYTES {
            truncated_by_bytes = true;
            continue;
        }
        output_bytes = output_bytes.saturating_add(line_bytes);
        selected.push((total_lines, text));
    }

    if !truncated_by_bytes && offset > total_lines && !(total_lines == 0 && offset == 1) {
        return Err(format!(
            "offset {offset} is out of range for \"{display}\" ({total_lines} lines)"
        ));
    }

    let end_line = selected
        .last()
        .map(|(n, _)| *n)
        .unwrap_or_else(|| offset.saturating_sub(1));
    let next_offset = end_line.saturating_add(1);
    let footer = if truncated_by_bytes {
        format!("(Output capped. Showing lines {offset}-{end_line}. Use offset={next_offset} to continue.)")
    } else if end_line < total_lines {
        format!("(Showing lines {offset}-{end_line} of {total_lines}. Use offset={next_offset} to continue.)")
    } else {
        format!("(End of file - total {total_lines} lines)")
    };
    let inner = if selected.is_empty() {
        footer
    } else {
        let body = selected
            .iter()
            .map(|(n, t)| format!("{n}: {t}"))
            .collect::<Vec<_>>()
            .join("\n");
        format!("{body}\n\n{footer}")
    };
    Ok(format!(
        "<path>{display}</path>\n<type>file</type>\n<content>\n{inner}\n</content>"
    ))
}

/// dsh `write`: full UTF-8 replace/create returning exact `<path>` envelope.
pub fn write(path: &Path, content: &str) -> Result<String, String> {
    let existed = path.exists();
    if path.is_dir() {
        return Err(format!("cannot write to directory: {}", path.display()));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, content).map_err(|e| e.to_string())?;
    let operation = if existed { "Updated" } else { "Created" };
    Ok(format!(
        "<path>{}</path>\n<type>file</type>\n<content>\n{operation} file\n</content>",
        path.display()
    ))
}

fn normalize_lf(text: &str) -> String {
    text.replace("\r\n", "\n")
}

/// dsh `edit`: literal LF-normalized replacement with unique-match default.
pub fn edit(
    path: &Path,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Result<String, String> {
    if old_string.is_empty() {
        return Err("old_string must be a non-empty string".to_string());
    }
    if old_string == new_string {
        return Err("old_string and new_string must differ".to_string());
    }
    let display = path.display().to_string();
    let content = normalize_lf(&utf8_file(path, 64 * 1024 * 1024)?);
    let old_norm = normalize_lf(old_string);
    let new_norm = normalize_lf(new_string);
    let replacements = content.matches(&old_norm).count();
    if replacements == 0 {
        let mut msg = format!("old_string was not found in \"{display}\"");
        if let Some(hint) = super::editmiss::edit_miss_hint(&content, &old_norm, &new_norm) {
            msg.push_str("\n\n");
            msg.push_str(&hint);
        }
        return Err(msg);
    }
    if !replace_all && replacements > 1 {
        return Err(format!(
            "old_string matched {replacements} times in \"{display}\"; provide a more specific old_string or set replace_all to true"
        ));
    }
    let updated = content.replace(&old_norm, &new_norm);
    std::fs::write(path, &updated).map_err(|e| e.to_string())?;
    if replace_all {
        Ok(format!(
            "The file {display} has been updated. All occurrences were successfully replaced."
        ))
    } else {
        Ok(format!("The file {display} has been updated successfully."))
    }
}

/// Plain full UTF-8 text read for `read_skill_ref` / `skill` loading.
pub fn read_text_plain(path: &Path) -> Result<String, String> {
    utf8_file(path, MAX_PLAIN_READ_BYTES)
}

/// Plain ranged slice (`{n}: {line}`) preserving `read_skill_ref` format.
pub fn read_line_slice(path: &Path, start_line: u64, end_line: u64) -> Result<String, String> {
    let content = utf8_file(path, MAX_PLAIN_READ_BYTES)?;
    let mut out: Vec<String> = Vec::new();
    let mut total_lines: u64 = 0;
    for (idx, line) in content.lines().enumerate() {
        let lineno = u64::try_from(idx).unwrap_or(u64::MAX).saturating_add(1);
        total_lines = lineno;
        if (start_line..=end_line).contains(&lineno) {
            if out.len() >= 500 {
                out.push("... (truncated)".to_string());
                break;
            }
            out.push(format!("{lineno}: {line}"));
        }
    }
    if start_line > total_lines {
        return Err(format!("file has {total_lines} lines"));
    }
    Ok(out.join("\n"))
}
