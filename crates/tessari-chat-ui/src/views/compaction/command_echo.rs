//! Immediate `/compact` command echo into in-memory chat rows before summary runs.

use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

/// Builds an in-memory copy of the chat with a user `/compact` bubble appended so
/// the user sees the command on screen immediately (~0 ms) while the ~30s summary
/// runs. The durable `/compact` row is persisted by the store and `reload_chats`
/// replaces this echo with DB state after compaction completes (no duplicates).
pub(crate) fn with_command_echo(chats: &[Chat], chat_id: ChatId, command: &str) -> Option<Chat> {
    let now = std::time::SystemTime::now();
    let mut chat = chats.iter().find(|c| c.id() == chat_id).cloned()?;
    let msg = ChatMessage::new(MessageId::new(), chat_id, Role::User, command, now).ok()?;
    chat.append(msg, now);
    Some(chat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_echo_adds_user_row_for_immediate_bubble() {
        let mut chat = Chat::new(ChatId::new(), std::time::SystemTime::now());
        let cid = chat.id();
        let seed = ChatMessage::new(
            MessageId::new(),
            cid,
            Role::User,
            "before",
            std::time::SystemTime::now(),
        )
        .unwrap_or_else(|e| panic!("seed: {e}"));
        chat.append(seed, std::time::SystemTime::now());

        let echoed = with_command_echo(&[chat.clone()], cid, "/compact");
        assert!(echoed.is_some());
        let echoed = echoed.unwrap_or_else(|| chat.clone());
        assert_eq!(echoed.messages().len(), 2);
        let last = echoed.messages().last();
        assert!(last.is_some_and(|m| m.role() == Role::User && m.content() == "/compact"));
        // Original slice is not mutated in place.
        assert_eq!(chat.messages().len(), 1);
        assert!(with_command_echo(&[chat], ChatId::new(), "/compact").is_none());
    }
}
