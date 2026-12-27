//! Conversation aggregate.

use std::time::SystemTime;

use tessari_chat_types::{ChatId, ProjectId, RemoteTarget};

use super::{ChatMessage, ChatMode, ExecutionStrategy};

/// Default title used when a conversation has no explicit title yet.
pub const UNTITLED_CHAT: &str = "New chat";

/// A conversation with its messages.
#[derive(Debug, Clone)]
pub struct Chat {
    id: ChatId,
    title: String,
    created_at: SystemTime,
    updated_at: SystemTime,
    messages: Vec<ChatMessage>,
    project_id: Option<ProjectId>,
    working_dir: Option<String>,
    execution_strategy: ExecutionStrategy,
    worktree_dir: Option<String>,
    remote_target: Option<RemoteTarget>,
    chat_mode: ChatMode,
}

impl Chat {
    /// Opens a new conversation.
    pub fn new(id: ChatId, now: SystemTime) -> Self {
        Self {
            id,
            title: UNTITLED_CHAT.to_string(),
            created_at: now,
            updated_at: now,
            messages: Vec::new(),
            project_id: None,
            working_dir: None,
            execution_strategy: ExecutionStrategy::default(),
            worktree_dir: None,
            remote_target: None,
            chat_mode: ChatMode::default(),
        }
    }

    /// Rebuilds an aggregate from stored parts (storage layer conversion).
    pub fn from_parts(
        id: ChatId,
        title: String,
        created_at: SystemTime,
        updated_at: SystemTime,
        messages: Vec<ChatMessage>,
        project_id: Option<ProjectId>,
        working_dir: Option<String>,
    ) -> Self {
        Self {
            id,
            title,
            created_at,
            updated_at,
            messages,
            project_id,
            working_dir,
            execution_strategy: ExecutionStrategy::default(),
            worktree_dir: None,
            remote_target: None,
            chat_mode: ChatMode::default(),
        }
    }

    /// Conversation id.
    pub fn id(&self) -> ChatId {
        self.id
    }

    /// Display title.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Sets the display title (validation: non-empty after trim).
    pub fn set_title(&mut self, title: impl Into<String>) -> crate::Result<()> {
        let title = title.into();
        if title.trim().is_empty() {
            return Err(crate::Error::Validation("chat title is empty"));
        }
        self.title = title;
        Ok(())
    }

    /// Derives a title from the first user message (first line, capped).
    pub fn derive_title(&mut self) {
        if self.title == UNTITLED_CHAT {
            if let Some(message) = self
                .messages
                .iter()
                .find(|message| message.role() == super::Role::User)
            {
                let first_line = message.content().lines().next().unwrap_or_default();
                const MAX_TITLE_CHARS: usize = 48;
                let cut = first_line
                    .char_indices()
                    .nth(MAX_TITLE_CHARS)
                    .map(|(index, _)| index)
                    .unwrap_or(first_line.len());
                let title = first_line[..cut].trim();
                if !title.is_empty() {
                    self.title = title.to_string();
                }
            }
        }
    }

    /// Creation timestamp.
    pub fn created_at(&self) -> SystemTime {
        self.created_at
    }

    /// Last update timestamp.
    pub fn updated_at(&self) -> SystemTime {
        self.updated_at
    }

    /// Appends a message and bumps `updated_at`.
    pub fn append(&mut self, message: ChatMessage, now: SystemTime) {
        self.messages.push(message);
        self.updated_at = now;
        self.derive_title();
    }

    /// Messages in insertion order.
    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    /// The project this conversation belongs to, if any.
    pub fn project_id(&self) -> Option<ProjectId> {
        self.project_id
    }

    /// Moves the conversation into (or out of) a project.
    pub fn set_project_id(&mut self, project_id: Option<ProjectId>) {
        self.project_id = project_id;
    }

    /// The chat's working directory (file/tools work happens there).
    pub fn working_dir(&self) -> Option<&str> {
        self.working_dir.as_deref()
    }

    /// Sets the chat's working directory.
    pub fn set_working_dir(&mut self, working_dir: impl Into<String>) {
        self.working_dir = Some(working_dir.into());
    }

    /// Returns the execution strategy (`Local` by default).
    pub fn execution_strategy(&self) -> ExecutionStrategy {
        self.execution_strategy
    }

    /// Recorded Git worktree path for `Worktree` strategy, when created.
    pub fn worktree_dir(&self) -> Option<&str> {
        self.worktree_dir.as_deref()
    }

    /// Sets execution strategy and recorded worktree path on the aggregate.
    pub fn set_worktree_binding(
        &mut self,
        strategy: ExecutionStrategy,
        worktree_dir: Option<String>,
    ) {
        self.execution_strategy = strategy;
        self.worktree_dir = worktree_dir;
    }

    /// Remote SSH working location (`None` means local machine execution).
    pub fn remote_target(&self) -> Option<&RemoteTarget> {
        self.remote_target.as_ref()
    }

    /// Sets or clears the remote SSH working location on the aggregate.
    pub fn set_remote_target(&mut self, target: Option<RemoteTarget>) {
        self.remote_target = target;
    }

    /// Returns the chat's `Chat` / `Coding` mode (`Chat` by default).
    pub fn chat_mode(&self) -> ChatMode {
        self.chat_mode
    }

    /// Sets the chat's `Chat` / `Coding` mode on the aggregate.
    pub fn set_chat_mode(&mut self, mode: ChatMode) {
        self.chat_mode = mode;
    }
}

#[cfg(test)]
mod tests {
    use tessari_chat_types::MessageId;

    use super::*;
    use crate::chats::{ChatMessage, Role};

    fn user_message(chat_id: ChatId, content: &str) -> ChatMessage {
        ChatMessage::new(
            MessageId::new(),
            chat_id,
            Role::User,
            content,
            SystemTime::now(),
        )
        .unwrap()
    }

    #[test]
    fn appends_and_derives_title_from_first_user_line() {
        let id = ChatId::new();
        let mut chat = Chat::new(id, SystemTime::now());
        chat.append(
            user_message(
                id,
                "Explain quantum computing in simple terms\nand be brief.",
            ),
            SystemTime::now(),
        );
        assert_eq!(chat.messages().len(), 1);
        assert_eq!(chat.title(), "Explain quantum computing in simple terms");
    }

    #[test]
    fn keeps_explicit_title() {
        let id = ChatId::new();
        let mut chat = Chat::new(id, SystemTime::now());
        chat.set_title("Physics").unwrap();
        chat.append(user_message(id, "hello"), SystemTime::now());
        assert_eq!(chat.title(), "Physics");
    }

    #[test]
    fn title_cut_at_max_chars() {
        let id = ChatId::new();
        let mut chat = Chat::new(id, SystemTime::now());
        let long = "a".repeat(80);
        chat.append(user_message(id, &long), SystemTime::now());
        assert_eq!(chat.title().chars().count(), 48);
    }

    #[test]
    fn rejects_empty_title() {
        let mut chat = Chat::new(ChatId::new(), SystemTime::now());
        assert!(chat.set_title("  ").is_err());
    }
}
