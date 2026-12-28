//! DB row representations (exact copies of what is stored).

use serde::{Deserialize, Serialize};
use tessari_chat_core::chats::{ChatMode, ExecutionStrategy};
use tessari_chat_types::RemoteTarget;

fn default_execution_strategy_str() -> String {
    ExecutionStrategy::Local.as_str().to_string()
}

fn is_local_strategy_str(s: &str) -> bool {
    s == ExecutionStrategy::Local.as_str()
}

fn default_chat_mode_str() -> String {
    ChatMode::Chat.as_str().to_string()
}

fn is_chat_mode_str(s: &str) -> bool {
    s == ChatMode::Chat.as_str()
}

/// Stored chat row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChatEntity {
    /// Chat id (uuid string).
    pub id: String,
    /// Display title.
    pub title: String,
    /// Creation time (unix millis).
    pub created_at_millis: i64,
    /// Last update time (unix millis).
    pub updated_at_millis: i64,
    /// Owning project id (uuid string), when grouped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    /// Working directory for file/tools work in this chat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_dir: Option<String>,
    /// Per-chat execution strategy (`local` default, omitted for `local`).
    #[serde(
        default = "default_execution_strategy_str",
        skip_serializing_if = "is_local_strategy_str"
    )]
    pub execution_strategy: String,
    /// Persisted git worktree directory for `Worktree` strategy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_dir: Option<String>,
    /// Persisted remote SSH working location (`None` = local machine).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_target: Option<RemoteTarget>,
    /// Per-chat `Chat`/`Coding` mode (`chat` default, omitted for `chat`).
    #[serde(
        default = "default_chat_mode_str",
        skip_serializing_if = "is_chat_mode_str"
    )]
    pub chat_mode: String,
}

/// Stored project row (a named group of chats).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProjectEntity {
    /// Project id (uuid string).
    pub id: String,
    /// Display name.
    pub name: String,
    /// Optional default folder for new chats (`None` on legacy rows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_working_dir: Option<String>,
    /// Default `Chat`/`Coding` mode for new chats (`chat` default, omitted for `chat`).
    #[serde(
        default = "default_chat_mode_str",
        skip_serializing_if = "is_chat_mode_str"
    )]
    pub default_chat_mode: String,
    /// Creation time (unix millis).
    pub created_at_millis: i64,
    /// Last update time (unix millis).
    pub updated_at_millis: i64,
}

/// Stored message row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct MessageEntity {
    /// Message id (uuid string).
    pub id: String,
    /// Owning chat id (uuid string).
    pub chat_id: String,
    /// Author role (`user` / `assistant` / `system`).
    pub role: String,
    /// Message body.
    pub content: String,
    /// Attached file/image path (drag & drop), when present.
    /// Legacy single-attachment slot: the first of `attachments`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attachment_path: Option<String>,
    /// Every attached file/image path (empty when none).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<String>,
    /// Prompt tokens the engine reported for this message, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    /// Completion tokens the engine reported for this message, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    /// Assistant reasoning text preserved for wire `<think>` continuity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Creation time (unix millis).
    pub created_at_millis: i64,
}
