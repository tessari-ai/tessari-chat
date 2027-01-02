//! `sidebar_control` strict tool contract and pure argument validator (`C18` `T-24`).

use serde_json::{json, Value};
use tessari_chat_core::engines::ToolSpec;

use super::super::validate_tool_args;

const DESCRIPTION: &str = "Control the user's left sidebar visibility and width so you can open, expand, narrow, or collapse it. action='show' expands it, 'hide' collapses it, 'toggle' flips it, 'set_width' sets width_px (220..480). Changes the visible left sidebar only for the calling foreground chat.";
const MIN_WIDTH_I64: i64 = 220;
const MAX_WIDTH_I64: i64 = 480;

/// Validated typed action for `sidebar_control`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarControlAction {
    /// Expand the left sidebar.
    Show,
    /// Collapse the left sidebar to the rail.
    Hide,
    /// Toggle left sidebar visibility.
    Toggle,
    /// Set sidebar width in logical pixels (`220..=480`).
    SetWidth(u16),
}

fn schema_value() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["action"],
        "properties": {
            "action": {
                "type": "string",
                "enum": ["show", "hide", "toggle", "set_width"],
                "description": "Left sidebar action: 'show' expands the sidebar for the user, 'hide' collapses it to the rail, 'toggle' flips visibility, 'set_width' sets sidebar width (requires width_px)."
            },
            "width_px": {
                "type": "integer",
                "minimum": 220,
                "maximum": 480,
                "description": "Sidebar width in logical pixels (clamped range 220..480). Required only when action is 'set_width'; forbidden otherwise."
            }
        }
    })
}

/// Builds the strict `ToolSpec` for `sidebar_control` (`additionalProperties: false`).
pub fn sidebar_control_tool_spec() -> ToolSpec {
    ToolSpec {
        name: "sidebar_control".to_string(),
        description: DESCRIPTION.to_string(),
        parameters_json: serde_json::to_string(&schema_value())
            .unwrap_or_else(|_| "{}".to_string()),
    }
}

/// Validates `sidebar_control` arguments: strict JSON schema plus conditional `width_px` rule and explicit `220..=480` bounds.
pub fn validate_sidebar_control_args(args: &Value) -> Result<SidebarControlAction, String> {
    validate_tool_args(&schema_value(), args, &["action", "width_px"], None)?;
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| "action must be a string".to_string())?;
    match action {
        "show" | "hide" | "toggle" => {
            if args.get("width_px").is_some() {
                return Err(format!(
                    "width_px is forbidden when action is '{action}' (only allowed for set_width)"
                ));
            }
            Ok(match action {
                "show" => SidebarControlAction::Show,
                "hide" => SidebarControlAction::Hide,
                _ => SidebarControlAction::Toggle,
            })
        }
        "set_width" => {
            let raw_w = args
                .get("width_px")
                .ok_or_else(|| "width_px is required when action is 'set_width'".to_string())?;
            let n = raw_w
                .as_i64()
                .ok_or_else(|| "width_px must be an integer in 220..480".to_string())?;
            if !(MIN_WIDTH_I64..=MAX_WIDTH_I64).contains(&n) {
                return Err(format!("width_px must be in 220..480 (got {n})"));
            }
            let w = u16::try_from(n).map_err(|_| "width_px out of range 220..480".to_string())?;
            Ok(SidebarControlAction::SetWidth(w))
        }
        other => Err(format!(
            "action must be one of show, hide, toggle, set_width (got {other})"
        )),
    }
}
