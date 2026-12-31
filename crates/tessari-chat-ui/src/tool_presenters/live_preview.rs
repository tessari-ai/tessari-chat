//! Live preview presenters for skill summary-only rows, running bash and running Write tail (W4).
//!
//! - C06 (`CB-06`): `skill` and `read_skill_ref` render one summary line with zero body preview.
//! - C07 (`CB-07`): running `bash` shows command head with `…` and `running...`; completion keeps command with result.
//! - C13 (`CB-13`): running `write` shows exact last 5 decoded lines of partial `content` from a bounded 16 KiB window.

use super::partial_json::extract_json_string;
use super::{PresenterBody, RowPresenter, TextPreviewModel};
use crate::tool_blocks::{CallStatus, ToolCallItem};

/// Maximum decoded characters window retained when extracting tail lines from partial JSON.
const TAIL_WINDOW_BYTES: usize = 16_384;
/// Chosen last-lines window size for running Write preview (C13 allows 3–5; exact 5 tested).
pub(crate) const WRITE_TAIL_LINES: usize = 5;
/// Command head characters kept before `…` in running bash preview.
const BASH_HEAD_CAP: usize = 120;

/// Whether a tool card is a skill/ref load that renders ONLY one summary line.
pub(crate) fn is_skill_summary_tool(name: &str) -> bool {
    matches!(name, "skill" | "read_skill_ref")
}

fn arg_str(args: &serde_json::Value, k: &str) -> Option<String> {
    args.get(k)
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty())
}

/// One-line summary text carrying skill/ref name and status (C06 header/summary).
pub(crate) fn skill_summary_line(item: &ToolCallItem) -> String {
    let args: serde_json::Value =
        serde_json::from_str(&item.arguments).unwrap_or(serde_json::Value::Null);
    let status = item.status.label();
    if item.name == "read_skill_ref" {
        let skill = arg_str(&args, "skill").unwrap_or_else(|| item.target.clone());
        let file = arg_str(&args, "file").unwrap_or_else(|| item.target.clone());
        format!("skill ref loaded: {skill} · {file} ({status})")
    } else {
        let name = arg_str(&args, "name")
            .or_else(|| arg_str(&args, "skill"))
            .unwrap_or_else(|| item.target.clone());
        format!("skill loaded: {name} ({status})")
    }
}

/// Truncates command text to at most `cap` characters keeping head and `…` ellipsis.
pub(crate) fn truncate_command_head(cmd: &str, cap: usize) -> String {
    let one_line = cmd.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.chars().count() > cap {
        let head: String = one_line.chars().take(cap).collect();
        format!("{head}…")
    } else {
        one_line
    }
}

/// Decodes string field `key` from complete OR partial (unterminated) JSON arguments.
pub(crate) fn extract_partial_json_string(raw: &str, key: &str) -> Option<String> {
    extract_json_string(raw, key, TAIL_WINDOW_BYTES)
}

fn bash_command_raw(item: &ToolCallItem) -> String {
    extract_partial_json_string(&item.arguments, "command")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| item.target.clone())
}

/// Full command line `$ <command>` for bash cards (head bounded to 240 chars).
pub(crate) fn bash_command_line(item: &ToolCallItem) -> String {
    format!("$ {}", truncate_command_head(&bash_command_raw(item), 240))
}

/// Running bash body showing command head + ellipsis and `running...` status.
pub(crate) fn bash_running_body(item: &ToolCallItem) -> PresenterBody {
    PresenterBody::Text(TextPreviewModel {
        lines: vec![
            format!(
                "$ {}",
                truncate_command_head(&bash_command_raw(item), BASH_HEAD_CAP)
            ),
            item.status.label().to_string(),
        ],
        hidden_lines: 0,
    })
}

fn tail_lines_exact(text: &str, k: usize) -> Option<(Vec<String>, usize)> {
    let all: Vec<&str> = text.lines().collect();
    if all.is_empty() {
        return None;
    }
    let skip = all.len().saturating_sub(k);
    let lines = all[skip..].iter().map(|s| (*s).to_string()).collect();
    Some((lines, skip))
}

/// Running write body showing exact last 5 decoded lines of partial `content` (or draft `output` tail).
pub(crate) fn write_running_tail_body(item: &ToolCallItem) -> PresenterBody {
    if item.status != CallStatus::Pending {
        return PresenterBody::None;
    }
    let content = extract_partial_json_string(&item.arguments, "content").unwrap_or_default();
    let source = if !content.is_empty() {
        content.as_str()
    } else {
        item.output.as_str()
    };
    match tail_lines_exact(source, WRITE_TAIL_LINES) {
        Some((lines, skip)) if lines.iter().any(|l| !l.trim().is_empty()) => {
            PresenterBody::Text(TextPreviewModel {
                lines,
                hidden_lines: skip,
            })
        }
        _ => PresenterBody::None,
    }
}

fn shown_output(output: &str) -> String {
    let shown: String = output.chars().take(2_000).collect();
    if shown.trim().is_empty() {
        "(no output)".to_string()
    } else if output.chars().count() > 2_000 {
        format!("{shown}...")
    } else {
        shown
    }
}

/// Single source of truth for expanded text body shared by view and tests.
pub(crate) fn expanded_text_body(
    item: &ToolCallItem,
    model: &RowPresenter,
    has_diff: bool,
) -> Option<String> {
    match item.name.as_str() {
        "bash" | "shell" | "run_command" => {
            if item.status == CallStatus::Pending {
                if let PresenterBody::Text(tm) = &model.body {
                    if !tm.lines.is_empty() {
                        return Some(tm.lines.join("\n"));
                    }
                }
                return Some(shown_output(&item.output));
            }
            let cmd = bash_command_line(item);
            if item.output.trim().is_empty() {
                Some(cmd)
            } else {
                Some(format!("{cmd}\n{}", shown_output(&item.output)))
            }
        }
        "write" | "write_file" => {
            if item.status == CallStatus::Pending {
                if let PresenterBody::Text(tm) = &model.body {
                    if !tm.lines.is_empty() {
                        return Some(tm.lines.join("\n"));
                    }
                }
                return Some(shown_output(&item.output));
            }
            if has_diff {
                None
            } else {
                Some(shown_output(&item.output))
            }
        }
        _ => None,
    }
}
