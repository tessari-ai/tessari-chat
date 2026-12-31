//! Pure per-family row presenter view models for tool calls (`R-006`).
//! Pure functions: no disk/network access, no UI-thread blocking, bounded outputs.

use std::collections::HashMap;

use serde_json::Value;

use crate::tool_blocks::{CallStatus, ToolCallItem, ToolGroup};

mod findings_model;
pub(crate) mod live_preview;
pub(crate) mod partial_json;
mod table_model;

pub use findings_model::{FindingRowModel, FindingsModel};
pub(crate) use live_preview::{expanded_text_body, is_skill_summary_tool};
pub use table_model::{TableCellModel, TableModel};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextPreviewModel {
    pub lines: Vec<String>,
    pub hidden_lines: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TodoRowModel {
    pub marker: String,
    pub status_label: &'static str,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChecklistModel {
    pub done: usize,
    pub total: usize,
    pub rows: Vec<TodoRowModel>,
    pub hidden_items: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QaPairModel {
    pub question: String,
    pub answer: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QaModel {
    pub summary_text: String,
    pub pairs: Vec<QaPairModel>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliverableModel {
    pub name: String,
    pub path: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceModel {
    pub title: String,
    pub url: String,
    pub host: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PresenterBody {
    None,
    Table(TableModel),
    Findings(FindingsModel),
    Text(TextPreviewModel),
    Checklist(ChecklistModel),
    Questions(QaModel),
    Deliverables {
        items: Vec<DeliverableModel>,
        hidden_items: usize,
    },
    Sources {
        items: Vec<SourceModel>,
        hidden_items: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowPresenter {
    pub summary: String,
    pub body: PresenterBody,
    pub error_preview: Option<String>,
}

pub fn group_status_text(group: &ToolGroup) -> String {
    let pending = group.calls.iter().any(|c| c.status == CallStatus::Pending);
    if pending {
        "running...".to_string()
    } else if group.failed_count > 0 {
        String::new()
    } else {
        "done".to_string()
    }
}

fn non_empty_lines(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect()
}

fn head_text_body(text: &str, cap: usize) -> PresenterBody {
    let all = non_empty_lines(text);
    let hidden = all.len().saturating_sub(cap);
    let lines = all.into_iter().take(cap).collect();
    PresenterBody::Text(TextPreviewModel {
        lines,
        hidden_lines: hidden,
    })
}

fn tail_text_body(text: &str, cap: usize) -> PresenterBody {
    let all = non_empty_lines(text);
    let skip = all.len().saturating_sub(cap);
    let lines: Vec<String> = all.into_iter().skip(skip).collect();
    PresenterBody::Text(TextPreviewModel {
        lines,
        hidden_lines: skip,
    })
}

fn error_preview_of(output: &str) -> Option<String> {
    if output.trim().is_empty() {
        return None;
    }
    let all = non_empty_lines(output);
    let start = all.len().saturating_sub(2);
    let picked: Vec<String> = all[start..]
        .iter()
        .map(|l| l.trim().chars().take(160).collect())
        .collect();
    if picked.is_empty() {
        None
    } else {
        Some(picked.join("\n"))
    }
}

fn parse_json(raw: &str) -> Value {
    // Dynamic per-tool argument JSON: schemas vary by R-005 tool contract; parsed once here.
    serde_json::from_str(raw).unwrap_or(Value::Null)
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn basename_of(path: &str) -> String {
    let clean = path.trim_end_matches('/');
    clean.rsplit('/').next().unwrap_or(clean).to_string()
}

fn host_of(url: &str) -> String {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    rest.split(['/', '?', '#'])
        .next()
        .unwrap_or(rest)
        .to_string()
}

fn parse_sources(output: &str) -> Vec<SourceModel> {
    let mut sources = Vec::new();
    let mut in_sources = false;
    for line in output.lines() {
        let t = line.trim();
        if t == "Sources:" {
            in_sources = true;
            continue;
        }
        if !in_sources {
            continue;
        }
        if let Some(rest) = t.strip_prefix("- [") {
            if let Some(mid) = rest.find("](") {
                let title = &rest[..mid];
                let after = &rest[mid + 2..];
                if let Some(end) = after.find(')') {
                    let url = &after[..end];
                    if !title.is_empty() && url.starts_with("http") {
                        sources.push(SourceModel {
                            title: title.to_string(),
                            url: url.to_string(),
                            host: host_of(url),
                        });
                    }
                }
            }
        }
    }
    sources
}

pub fn present_item(item: &ToolCallItem, expanded: bool) -> RowPresenter {
    let error_preview = if item.status == CallStatus::Failed {
        error_preview_of(&item.output)
    } else {
        None
    };
    let summary = if live_preview::is_skill_summary_tool(&item.name) {
        live_preview::skill_summary_line(item)
    } else {
        item.target.clone()
    };
    let body = match item.name.as_str() {
        "bash" | "shell" | "run_command" => {
            if item.status == CallStatus::Pending {
                live_preview::bash_running_body(item)
            } else if expanded {
                head_text_body(&item.output, 100)
            } else {
                tail_text_body(&item.output, 5)
            }
        }
        "glob" | "grep" | "find_files" | "search_in_files" => {
            let cap = if expanded { 15 } else { 5 };
            head_text_body(&item.output, cap)
        }
        "read" | "read_file" | "read_image" => {
            if expanded {
                head_text_body(&item.output, 80)
            } else {
                head_text_body(&item.output, 0)
            }
        }
        "str_replace_editor" => {
            let args = parse_json(&item.arguments);
            if str_field(&args, "command") == Some("view") {
                let cap = if expanded { 80 } else { 5 };
                head_text_body(&item.output, cap)
            } else {
                PresenterBody::None
            }
        }
        "write" | "write_file" => {
            if item.status == CallStatus::Pending {
                live_preview::write_running_tail_body(item)
            } else {
                PresenterBody::None
            }
        }
        "edit" | "edit_file" => PresenterBody::None,
        "skill" | "list_skills" => {
            if live_preview::is_skill_summary_tool(&item.name) {
                PresenterBody::None
            } else {
                let cap = if expanded { 20 } else { 3 };
                head_text_body(&item.output, cap)
            }
        }
        "read_skill_ref" => {
            if live_preview::is_skill_summary_tool(&item.name) {
                PresenterBody::None
            } else {
                let cap = if expanded { 80 } else { 0 };
                head_text_body(&item.output, cap)
            }
        }
        "plugin_hook" => head_text_body(&item.output, if expanded { 40 } else { 4 }),
        "todo_write" => {
            let args = parse_json(&item.arguments);
            if let Some(todos) = args.get("todos").and_then(Value::as_array) {
                let mut done = 0usize;
                let all: Vec<TodoRowModel> = todos
                    .iter()
                    .map(|t| {
                        let status = str_field(t, "status").unwrap_or("pending");
                        let (marker, status_label) = match status {
                            "completed" => {
                                done = done.saturating_add(1);
                                ("[x]", "completed")
                            }
                            "in_progress" => ("[>]", "in_progress"),
                            _ => ("[ ]", "pending"),
                        };
                        TodoRowModel {
                            marker: marker.to_string(),
                            status_label,
                            text: str_field(t, "content").unwrap_or("").to_string(),
                        }
                    })
                    .collect();
                let total = all.len();
                let cap = if expanded { 50 } else { 8 };
                let rows: Vec<TodoRowModel> = all.into_iter().take(cap).collect();
                let hidden_items = total.saturating_sub(rows.len());
                return RowPresenter {
                    summary: format!("Todos: {done}/{total} done"),
                    body: PresenterBody::Checklist(ChecklistModel {
                        done,
                        total,
                        rows,
                        hidden_items,
                    }),
                    error_preview,
                };
            }
            head_text_body(&item.output, if expanded { 80 } else { 5 })
        }
        "ask_user_question" => {
            let args = parse_json(&item.arguments);
            let mut questions: HashMap<String, String> = HashMap::new();
            if let Some(qs) = args.get("questions").and_then(Value::as_array) {
                for q in qs {
                    if let Some(id) = str_field(q, "id") {
                        let text = str_field(q, "question").unwrap_or(id);
                        questions.insert(id.to_string(), text.to_string());
                    }
                }
            }
            let parsed = serde_json::from_str::<Value>(&item.output).ok();
            if let Some(answers) = parsed
                .as_ref()
                .and_then(|v| v.get("answers"))
                .and_then(Value::as_array)
            {
                let mut pairs = Vec::new();
                let mut any_answered = false;
                for a in answers {
                    let id = str_field(a, "id").unwrap_or("");
                    let selected: Vec<String> = a
                        .get("selected")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    let custom = str_field(a, "custom").unwrap_or("").trim().to_string();
                    let mut parts = selected.clone();
                    if !custom.is_empty() {
                        parts.push(custom);
                    }
                    if !parts.is_empty() {
                        any_answered = true;
                    }
                    let question = questions.get(id).cloned().unwrap_or_else(|| id.to_string());
                    pairs.push(QaPairModel {
                        question,
                        answer: if parts.is_empty() {
                            "(skipped)".to_string()
                        } else {
                            parts.join(", ")
                        },
                    });
                }
                let summary_text = if any_answered {
                    format!("Asked you {} questions (answered)", pairs.len())
                } else {
                    format!("Asked you {} questions (question dismissed)", pairs.len())
                };
                return RowPresenter {
                    summary: summary_text.clone(),
                    body: PresenterBody::Questions(QaModel {
                        summary_text,
                        pairs,
                    }),
                    error_preview,
                };
            }
            head_text_body(&item.output, if expanded { 20 } else { 0 })
        }
        "web_search" => {
            let sources = parse_sources(&item.output);
            if !sources.is_empty() {
                let total = sources.len();
                let cap = if expanded { 10 } else { 3 };
                let items: Vec<SourceModel> = sources.into_iter().take(cap).collect();
                let hidden_items = total.saturating_sub(items.len());
                return RowPresenter {
                    summary: format!("Web search sources ({total})"),
                    body: PresenterBody::Sources {
                        items,
                        hidden_items,
                    },
                    error_preview,
                };
            }
            head_text_body(&item.output, if expanded { 20 } else { 5 })
        }
        "web_fetch" => {
            let (head, body_text) = match item.output.find("\n\n") {
                Some(pos) => (&item.output[..pos], &item.output[pos + 2..]),
                None => (
                    item.output.lines().next().unwrap_or(""),
                    item.output.as_str(),
                ),
            };
            let cap = if expanded { 80 } else { 10 };
            return RowPresenter {
                summary: head.trim().to_string(),
                body: head_text_body(body_text, cap),
                error_preview,
            };
        }
        "NotebookEdit" => head_text_body(&item.output, if expanded { 20 } else { 1 }),
        "ReportFindings" => {
            return findings_model::present_report_findings(item, expanded, error_preview);
        }
        "draw_table" => {
            let args = parse_json(&item.arguments);
            if item.status != CallStatus::Failed {
                if let Some(model) = table_model::build_table_model(&args, expanded) {
                    return RowPresenter {
                        summary,
                        body: PresenterBody::Table(model),
                        error_preview,
                    };
                }
            }
            head_text_body(&item.output, if expanded { 20 } else { 0 })
        }
        "present" => {
            let args = parse_json(&item.arguments);
            if let Some(files) = args.get("files").and_then(Value::as_array) {
                if !files.is_empty() {
                    let all: Vec<DeliverableModel> = files
                        .iter()
                        .filter_map(|f| {
                            let path = str_field(f, "path")?.to_string();
                            Some(DeliverableModel {
                                name: basename_of(&path),
                                path,
                                description: str_field(f, "description").unwrap_or("").to_string(),
                            })
                        })
                        .collect();
                    let total = all.len();
                    let cap = if expanded { 8 } else { 3 };
                    let items: Vec<DeliverableModel> = all.into_iter().take(cap).collect();
                    let hidden_items = total.saturating_sub(items.len());
                    return RowPresenter {
                        summary: format!("Presented {total} file(s)"),
                        body: PresenterBody::Deliverables {
                            items,
                            hidden_items,
                        },
                        error_preview,
                    };
                }
            }
            head_text_body(&item.output, if expanded { 20 } else { 0 })
        }
        "terminal_send" | "terminal_read" | "terminal_open" | "terminal_list" => {
            let cap = if expanded { 200 } else { 3 };
            tail_text_body(&item.output, cap)
        }
        _ => head_text_body(&item.output, if expanded { 20 } else { 0 }),
    };

    RowPresenter {
        summary,
        body,
        error_preview,
    }
}

/// Canonical workspace-confined regular file target for `present` Open clicks.
pub fn canonical_present_target(
    path: &str,
    working_dir: Option<&str>,
) -> Option<std::path::PathBuf> {
    let root_str = working_dir.map(str::trim).filter(|s| !s.is_empty())?;
    let root = std::path::PathBuf::from(root_str).canonicalize().ok()?;
    if !root.is_dir() {
        return None;
    }
    let raw = std::path::PathBuf::from(path);
    let cand = if raw.is_absolute() {
        raw
    } else {
        root.join(raw)
    };
    let canon = cand.canonicalize().ok()?;
    if canon.starts_with(&root) && canon.is_file() {
        Some(canon)
    } else {
        None
    }
}

#[cfg(test)]
#[path = "tool_presenters_ext_tests.rs"]
mod ext_tests;

#[cfg(test)]
mod live_preview_tests;

#[cfg(test)]
#[path = "tool_presenters_table_tests.rs"]
mod table_tests;

#[cfg(test)]
#[path = "tool_presenters_path_tests.rs"]
mod path_tests;

#[cfg(test)]
#[path = "tool_presenters_tests.rs"]
mod tests;
