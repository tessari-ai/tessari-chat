//! Persisted per-chat terminal-overflow lock state in settings KV.

use serde::{Deserialize, Serialize};
use tessari_chat_types::ChatId;

/// Persisted terminal chat lock record (survives reload via settings KV).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalChatLock {
    pub reason: String,
    pub marked_at_ms: u64,
}

pub fn terminal_lock_key(chat_id: ChatId) -> String {
    format!("chat_terminal_lock:{chat_id}")
}

pub async fn save_terminal_lock(
    settings: &tessari_chat_storage::settings::SettingsService,
    chat_id: ChatId,
    lock: &TerminalChatLock,
) -> Result<(), String> {
    settings
        .set(&terminal_lock_key(chat_id), lock)
        .await
        .map_err(|e| format!("persist terminal chat lock failed: {e}"))
}

pub async fn load_terminal_lock(
    settings: &tessari_chat_storage::settings::SettingsService,
    chat_id: ChatId,
) -> Result<Option<TerminalChatLock>, String> {
    settings
        .get::<TerminalChatLock>(&terminal_lock_key(chat_id))
        .await
        .map_err(|e| format!("load terminal chat lock failed: {e}"))
}
