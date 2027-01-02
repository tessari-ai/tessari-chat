//! `open_file_in_panel` tool contract, argument validation and root-confined resolver (`C19`).

use std::path::{Component, Path, PathBuf};

use serde_json::{json, Value};
use tessari_chat_core::engines::ToolSpec;

use super::super::{resolve_inside, validate_tool_args};
use super::port::{bound_utf8, dispatch_port, PanelFileKind, SharedUiPanelPort, UiPanelAction};

const DESCRIPTION: &str = "Open an existing workspace file in the right side panel so the user can view it right now (image, video, audio, PDF/HTML, code or text, or file details). path must resolve inside the chat working roots and be a regular file. Pass focus=false only when the user asked for background display. Different from present, which only declares final deliverables.";

/// Validated arguments for `open_file_in_panel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenFileArgs {
    /// Raw user path argument (validated non-empty).
    pub path: String,
    /// Focus flag (default `true`).
    pub focus: bool,
}

/// Resolved regular file inside chat roots with typed viewer kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedOpenFile {
    /// Canonical file path.
    pub path: PathBuf,
    /// Typed viewer kind.
    pub kind: PanelFileKind,
}

fn schema_value() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["path"],
        "properties": {
            "path": {
                "type": "string",
                "minLength": 1,
                "description": "Path of an existing regular file inside the chat working roots (workspace-relative or absolute inside roots)."
            },
            "focus": {
                "type": "boolean",
                "default": true,
                "description": "When true (default) and the calling chat is foreground, open or expand the right side panel and show this file. Never lets background chats take over the visible panel."
            }
        }
    })
}

/// Builds the strict `ToolSpec` for `open_file_in_panel` (`additionalProperties: false`).
pub fn open_file_in_panel_tool_spec() -> ToolSpec {
    ToolSpec {
        name: "open_file_in_panel".to_string(),
        description: DESCRIPTION.to_string(),
        parameters_json: serde_json::to_string(&schema_value())
            .unwrap_or_else(|_| "{}".to_string()),
    }
}

/// Validates `open_file_in_panel` arguments (`focus` defaults to `true`, unknown keys refused).
pub fn validate_open_file_in_panel_args(args: &Value) -> Result<OpenFileArgs, String> {
    let Some(map) = args.as_object() else {
        return Err("open_file_in_panel arguments must be a JSON object".to_string());
    };
    for key in map.keys() {
        if key != "path" && key != "focus" {
            return Err(format!(
                "open_file_in_panel unknown argument '{key}' (additionalProperties: false)"
            ));
        }
    }
    let raw_path = match args.get("path").and_then(Value::as_str) {
        Some(p) if !p.trim().is_empty() => p.to_string(),
        _ => return Err("open_file_in_panel path must be a non-empty string".to_string()),
    };
    let focus = match args.get("focus") {
        None => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("open_file_in_panel focus must be a boolean".to_string()),
    };
    validate_tool_args(&schema_value(), args, &["path", "focus"], None)?;
    Ok(OpenFileArgs {
        path: raw_path,
        focus,
    })
}

/// Resolves `raw` strictly inside canonical `roots` as an existing regular file (symlink-aware).
pub fn resolve_open_file_in_roots(
    roots: &[PathBuf],
    raw: &str,
) -> Result<ResolvedOpenFile, String> {
    if roots.is_empty() {
        return Err("open_file_in_panel requires a working directory root".to_string());
    }
    if raw.trim().is_empty() {
        return Err("open_file_in_panel requires a non-empty path".to_string());
    }
    if Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(format!(
            "open_file_in_panel refuses '..' parent traversal in path: {raw}"
        ));
    }

    let candidate = resolve_inside(roots, raw)
        .map_err(|e| format!("open_file_in_panel path escapes or is unresolvable ({raw}): {e}"))?;
    let canon_path = std::fs::canonicalize(&candidate)
        .map_err(|_| format!("open_file_in_panel file not found: {raw}"))?;

    let mut canon_roots = Vec::with_capacity(roots.len());
    for r in roots {
        let cr = std::fs::canonicalize(r)
            .map_err(|e| format!("open_file_in_panel root canonicalization failed: {e}"))?;
        canon_roots.push(cr);
    }
    let inside = canon_roots
        .iter()
        .any(|cr| canon_path == *cr || canon_path.starts_with(cr));
    if !inside {
        return Err(format!(
            "open_file_in_panel canonical path escapes workspace roots: {raw}"
        ));
    }

    let meta = std::fs::metadata(&canon_path)
        .map_err(|e| format!("open_file_in_panel metadata error for {raw}: {e}"))?;
    if !meta.is_file() {
        return Err(format!(
            "open_file_in_panel target is not a regular file: {raw}"
        ));
    }

    let kind = PanelFileKind::from_path(&canon_path);
    Ok(ResolvedOpenFile {
        path: canon_path,
        kind,
    })
}

/// Executes `open_file_in_panel` after validating args and root containment before any port call.
pub fn execute_open_file(
    args: &Value,
    roots: &[PathBuf],
    port: Option<&SharedUiPanelPort>,
    owner_chat_id: &str,
) -> Result<String, String> {
    let parsed = validate_open_file_in_panel_args(args)?;
    let resolved = resolve_open_file_in_roots(roots, &parsed.path)?;
    let kind_label = resolved.kind.as_str();
    let action = UiPanelAction::OpenFile {
        path: resolved.path.clone(),
        kind: resolved.kind,
        focus: parsed.focus,
    };
    let port_reply = dispatch_port(port, owner_chat_id, action)?;
    let msg = format!(
        "open_file_in_panel applied {} ({}, focus={}) -> {port_reply}",
        resolved.path.display(),
        kind_label,
        parsed.focus
    );
    Ok(bound_utf8(&msg, 1024))
}
