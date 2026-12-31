//! Pure visibility rules for message-row copy actions (C03 / CB-03).

use tessari_chat_core::chats::Role;

/// Raw stored tool-turn rows start with the hammer marker (`⚒`) and render as
/// tool blocks, never as user/assistant text bubbles with a copy icon.
pub(crate) fn is_raw_tool_row(content: &str) -> bool {
    content.trim_start().starts_with('\u{2692}')
}

/// Whether the message copy icon belongs on this bubble's action row:
/// assistant non-tool text and user text bubbles only — never system notes
/// or raw tool-only rows.
pub(crate) fn copy_action_visible(role: Role, content: &str) -> bool {
    if is_raw_tool_row(content) {
        return false;
    }
    matches!(role, Role::Assistant | Role::User)
}
