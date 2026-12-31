//! Chat repository trait (crate-internal; services are the public API).

use async_trait::async_trait;

use super::{ChatEntity, MessageEntity, ProjectEntity};
use crate::Result;

/// Persistence operations for chats and messages.
#[async_trait]
pub(crate) trait ChatRepository: Send + Sync {
    /// Inserts or replaces a chat row.
    async fn save_chat(&self, chat: &ChatEntity) -> Result<()>;

    /// Loads a chat row.
    async fn get_chat(&self, id: &str) -> Result<Option<ChatEntity>>;

    /// Lists all chat rows (unordered; the service sorts).
    async fn list_chats(&self) -> Result<Vec<ChatEntity>>;

    /// Appends a message row.
    async fn append_message(&self, message: &MessageEntity) -> Result<()>;

    /// Deletes a chat row together with all of its message rows.
    /// Deletes boundary message and all later messages of the chat, returning deleted count.
    async fn delete_messages_from(&self, chat_id: &str, boundary_message_id: &str) -> Result<u64>;

    async fn delete_chat(&self, chat_id: &str) -> Result<()>;

    /// Lists message rows of a chat in storage (insertion) order.
    async fn list_messages(&self, chat_id: &str) -> Result<Vec<MessageEntity>>;

    /// Inserts or replaces a project row.
    async fn save_project(&self, project: &ProjectEntity) -> Result<()>;

    /// Loads a project row.
    async fn get_project(&self, id: &str) -> Result<Option<ProjectEntity>>;

    /// Lists all project rows (unordered; the service sorts).
    async fn list_projects(&self) -> Result<Vec<ProjectEntity>>;

    /// Deletes a project row and unlinks its chats in one atomic batch
    /// (chats become ungrouped, never deleted with the project).
    async fn delete_project(&self, project_id: &str) -> Result<()>;
}
