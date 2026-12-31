//! Staged chat revert domain tracker (non-destructive until commit).

use std::collections::BTreeMap;

use tessari_chat_types::{ChatId, MessageId};

use super::{ChatMessage, Role};

/// Typed error for invalid revert boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RevertError(pub String);

impl std::fmt::Display for RevertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RevertError {}

/// Result of staging a revert to a target user message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedRevert {
    pub target_message_id: MessageId,
    pub restored_prompt: String,
    pub hidden_count: usize,
}

/// Per-chat staged revert tracker (non-destructive until commit).
#[derive(Debug, Default)]
pub struct RevertTracker {
    targets: BTreeMap<ChatId, MessageId>,
}

impl RevertTracker {
    /// Stages a revert hiding `target` and all following messages from view.
    ///
    /// Underlying messages are never mutated here, so `clear` (unrevert) is always lossless.
    pub fn stage(
        &mut self,
        chat_id: ChatId,
        messages: &[ChatMessage],
        target: MessageId,
    ) -> Result<StagedRevert, RevertError> {
        let pos = messages
            .iter()
            .position(|m| m.id() == target)
            .ok_or_else(|| RevertError("revert target message not found in chat".to_string()))?;
        let msg = messages
            .get(pos)
            .ok_or_else(|| RevertError("revert target position invalid".to_string()))?;
        if msg.role() != Role::User || msg.content().trim().is_empty() {
            return Err(RevertError(
                "revert target must be a non-empty user prompt".to_string(),
            ));
        }
        let hidden_count = messages.len().saturating_sub(pos);
        let restored_prompt = msg.content().to_string();
        self.targets.insert(chat_id, target);
        Ok(StagedRevert {
            target_message_id: target,
            restored_prompt,
            hidden_count,
        })
    }

    /// Clears staged revert for `chat_id` (lossless unrevert).
    pub fn clear(&mut self, chat_id: ChatId) -> Option<MessageId> {
        self.targets.remove(&chat_id)
    }

    pub fn target_for(&self, chat_id: ChatId) -> Option<MessageId> {
        self.targets.get(&chat_id).copied()
    }

    /// Messages visible before staged target (`row.seq < hidden`); full slice when not staged.
    pub fn visible_messages<'a>(
        &self,
        chat_id: ChatId,
        messages: &'a [ChatMessage],
    ) -> &'a [ChatMessage] {
        match self
            .targets
            .get(&chat_id)
            .and_then(|target| messages.iter().position(|m| m.id() == *target))
        {
            Some(pos) => &messages[..pos.min(messages.len())],
            None => messages,
        }
    }

    /// Last non-empty user prompt before the current staged boundary (`/undo` selection).
    pub fn next_undo_target(
        &self,
        chat_id: ChatId,
        messages: &[ChatMessage],
    ) -> Option<(MessageId, String)> {
        self.visible_messages(chat_id, messages)
            .iter()
            .rev()
            .find(|m| m.role() == Role::User && !m.content().trim().is_empty())
            .map(|m| (m.id(), m.content().to_string()))
    }
}
