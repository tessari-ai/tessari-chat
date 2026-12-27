//! Standing system prompt selection by per-chat `ChatMode` (`C20`).

use tessari_chat_core::chats::ChatMode;
use tessari_chat_ui::ComposerMode;

/// Tool-information standing prompt block for the current `ComposerMode` (kept in both `ChatMode`s).
pub(crate) fn tool_info_system_prompt(mode: ComposerMode, working_dir: Option<&str>) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(dir) = working_dir.filter(|d| !d.trim().is_empty()) {
        if mode == ComposerMode::ChatOnly {
            parts.push(format!(
                "Working folder context: {dir} (tools are disabled in this mode)."
            ));
        } else {
            parts.push(format!("Working folder: {dir}. Run shell commands and create or edit files inside this folder (relative paths resolve against it); do not wander through parent or root folders unless the user gives another specific path."));
        }
    }
    if mode == ComposerMode::ChatOnly {
        parts
            .push("Answer directly without tools and never claim work you did not do.".to_string());
        return parts.join("\n\n");
    }
    parts.push(tessari_chat_infrastructure::tools::DSH_TOOL_SECTIONS.join("\n"));
    if mode == ComposerMode::ReadOnly {
        parts.push(
            "You are in Read only mode: inspect and answer, never modify files or run commands - write and bash tools are not available to you."
                .to_string(),
        );
    }
    parts.join("\n\n")
}

/// Built-in prompt blocks for a turn: `agent_system_prompt_for` in `Coding`; tool info only in `Chat`.
pub(crate) fn builtin_turn_prompt_blocks(
    chat_mode: ChatMode,
    mode: ComposerMode,
    working_dir: Option<&str>,
) -> Vec<String> {
    match chat_mode {
        ChatMode::Coding => super::agent_system_prompt_for(mode, working_dir)
            .into_iter()
            .collect(),
        ChatMode::Chat => vec![tool_info_system_prompt(mode, working_dir)],
    }
}

/// Leading standing system texts: per-mode built-in/tool blocks plus Settings user prompt in BOTH modes.
pub(crate) fn standing_system_texts(
    chat_mode: ChatMode,
    mode: ComposerMode,
    working_dir: Option<&str>,
    settings_system_prompt: &str,
) -> Vec<String> {
    let mut out = builtin_turn_prompt_blocks(chat_mode, mode, working_dir);
    if !settings_system_prompt.trim().is_empty() {
        out.push(format!(
            "Additional user instructions:\n{}",
            settings_system_prompt.trim()
        ));
    }
    out
}
