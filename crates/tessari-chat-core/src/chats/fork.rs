//! Pure chat fork boundary planner (`C30` / `CH-2`).

use tessari_chat_types::MessageId;

use super::ChatMessage;

/// Fork slice boundary relative to target message (`Before` excludes it, `Through` includes it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForkBoundary {
    Before,
    Through,
}

/// Typed error for invalid fork boundary requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkError(pub String);

impl std::fmt::Display for ForkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ForkError {}

/// Slices messages at `boundary_message_id` according to `Before` / `Through`.
pub fn fork_message_slice(
    messages: &[ChatMessage],
    boundary_message_id: MessageId,
    mode: ForkBoundary,
) -> Result<&[ChatMessage], ForkError> {
    let pos = messages
        .iter()
        .position(|m| m.id() == boundary_message_id)
        .ok_or_else(|| ForkError("fork boundary message not found".to_string()))?;
    let end = match mode {
        ForkBoundary::Before => pos,
        ForkBoundary::Through => pos.saturating_add(1).min(messages.len()),
    };
    Ok(&messages[..end])
}

/// Resolves effective fork target: explicit target first, else staged revert boundary.
pub fn default_fork_boundary(
    explicit: Option<MessageId>,
    staged_target: Option<MessageId>,
) -> Option<MessageId> {
    explicit.or(staged_target)
}

/// New branch chat title derived from source title.
pub fn next_fork_title(source_title: &str) -> String {
    format!("{source_title} (fork)")
}
