//! Shared session-executor dispatch for the three UI panel model tools.

use std::path::PathBuf;

use serde_json::Value;

use super::browser::execute_browser_control;
use super::openfile::execute_open_file;
use super::port::{bound_utf8, dispatch_port, SharedUiPanelPort, UiPanelAction};
use super::sidebar::validate_sidebar_control_args;

/// Dispatches one of `sidebar_control`, `open_file_in_panel`, `browser_control` via `ui_panel_port`.
pub fn execute_ui_panel_tool(
    name: &str,
    args: &Value,
    roots: &[PathBuf],
    port: Option<&SharedUiPanelPort>,
    owner_chat_id: &str,
) -> Result<String, String> {
    match name {
        "sidebar_control" => {
            let action = validate_sidebar_control_args(args)?;
            let reply = dispatch_port(port, owner_chat_id, UiPanelAction::Sidebar(action))?;
            Ok(bound_utf8(
                &format!("sidebar_control applied: {reply}"),
                1024,
            ))
        }
        "open_file_in_panel" => execute_open_file(args, roots, port, owner_chat_id),
        "browser_control" => execute_browser_control(args, port, owner_chat_id),
        other => Err(format!("unknown ui panel tool: {other}")),
    }
}
