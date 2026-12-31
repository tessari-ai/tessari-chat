//! StorageStore terminal-chat lock API (persisted KV + strict guards).

pub mod detector;
pub mod persistence;

use tessari_chat_types::ChatId;

use detector::TerminalSignalInput;
use persistence::TerminalChatLock;

impl crate::store::StorageStore {
    pub async fn mark_chat_terminal_overflow(
        &self,
        chat_id: ChatId,
        reason: String,
    ) -> Result<(), String> {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(0))
            .unwrap_or(0);
        let lock = TerminalChatLock {
            reason,
            marked_at_ms: now_ms,
        };
        persistence::save_terminal_lock(&self.services.settings, chat_id, &lock).await
    }

    pub async fn chat_terminal_overflow_lock(
        &self,
        chat_id: ChatId,
    ) -> Result<Option<TerminalChatLock>, String> {
        persistence::load_terminal_lock(&self.services.settings, chat_id).await
    }

    pub async fn detect_and_mark_terminal_signal(
        &self,
        chat_id: ChatId,
        signal: &TerminalSignalInput,
    ) -> Result<bool, String> {
        match detector::detect_terminal_chat_signal(signal) {
            Some(reason) => {
                self.mark_chat_terminal_overflow(chat_id, reason).await?;
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

#[cfg(test)]
mod integration;
#[cfg(test)]
mod tests;
