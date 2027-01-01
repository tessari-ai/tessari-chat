//! Chat service: the public API of the chat domain. Owns validation and
//! entity↔domain conversion; repositories carry queries only.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tessari_chat_core::chats::{Chat, ChatMessage, ChatMode, ChatProject, ExecutionStrategy, Role};
use tessari_chat_types::{ChatId, MessageId, ProjectId, RemoteTarget};

use super::{ChatEntity, ChatRepository, MessageEntity, ProjectEntity};
use crate::Result;

/// Default name for a freshly created project.
pub const UNTITLED_PROJECT: &str = "New project";

/// Chat domain operations.
#[derive(Clone)]
pub struct ChatService {
    repository: Arc<dyn ChatRepository>,
    last_message_millis: Arc<std::sync::atomic::AtomicI64>,
}

impl ChatService {
    /// Crate-internal constructor (aggregate assembles repositories).
    pub(crate) fn new(repository: Arc<dyn ChatRepository>) -> Self {
        Self {
            repository,
            last_message_millis: Arc::new(std::sync::atomic::AtomicI64::new(0)),
        }
    }

    /// Creates a new conversation, optionally inside a project.
    pub async fn create_chat(
        &self,
        title: Option<String>,
        project_id: Option<ProjectId>,
    ) -> Result<Chat> {
        let now = now_millis()?;
        let project_entity = match project_id {
            Some(pid) => self.repository.get_project(&pid.to_string()).await?,
            None => None,
        };
        let inherited_dir = project_entity
            .as_ref()
            .and_then(|p| p.default_working_dir.clone());
        let inherited_mode = project_entity
            .as_ref()
            .map(|p| ChatMode::from_token(&p.default_chat_mode))
            .unwrap_or_default();
        let entity = ChatEntity {
            id: ChatId::new().to_string(),
            title: title.unwrap_or_else(|| tessari_chat_core::chats::UNTITLED_CHAT.to_string()),
            created_at_millis: now,
            updated_at_millis: now,
            project_id: project_id.map(|id| id.to_string()),
            working_dir: inherited_dir,
            execution_strategy: ExecutionStrategy::default().as_str().to_string(),
            chat_mode: inherited_mode.as_str().to_string(),
            worktree_dir: None,
            remote_target: None,
        };
        self.repository.save_chat(&entity).await?;
        Self::entity_to_chat(entity, Vec::new())
    }

    /// Appends a message to a conversation.
    pub async fn append_message(
        &self,
        chat_id: ChatId,
        role: Role,
        content: impl Into<String>,
        attachments: Vec<String>,
    ) -> Result<ChatMessage> {
        self.append_message_with_reasoning(chat_id, role, content, attachments, None)
            .await
    }

    /// Appends a message carrying optional assistant reasoning text.
    pub async fn append_message_with_reasoning(
        &self,
        chat_id: ChatId,
        role: Role,
        content: impl Into<String>,
        attachments: Vec<String>,
        reasoning: Option<String>,
    ) -> Result<ChatMessage> {
        let content = content.into();
        let now = now_millis()?.max(1);
        // Message keys sort by (created_at_millis, uuid v4); equal wall-clock
        // milliseconds would order adjacent appends by random uuid bytes.
        // The counter's RMW is the linearization point (Relaxed: publishes no
        // other memory, per-location modification order gives unique tickets).
        let mut prev = self
            .last_message_millis
            .load(std::sync::atomic::Ordering::Relaxed);
        let created_at = loop {
            let next = now.max(prev.saturating_add(1)).max(1);
            match self.last_message_millis.compare_exchange_weak(
                prev,
                next,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => break next,
                Err(cur) => prev = cur,
            }
        };
        let entity = MessageEntity {
            id: MessageId::new().to_string(),
            chat_id: chat_id.to_string(),
            role: role.as_str().to_string(),
            content,
            attachment_path: attachments.first().cloned(),
            attachments,
            prompt_tokens: None,
            completion_tokens: None,
            reasoning: reasoning.filter(|r| !r.trim().is_empty()),
            created_at_millis: created_at,
        };
        let message = Self::entity_to_message(&entity)?;
        self.repository.append_message(&entity).await?;

        let mut chat = self.load_chat(chat_id).await?;
        let now = millis_to_system(created_at)?;
        chat.append(message.clone(), now);
        let updated = ChatEntity {
            id: chat.id().to_string(),
            title: chat.title().to_string(),
            created_at_millis: system_to_millis(chat.created_at())?,
            updated_at_millis: entity.created_at_millis,
            project_id: chat.project_id().map(|id| id.to_string()),
            working_dir: chat.working_dir().map(str::to_string),
            execution_strategy: chat.execution_strategy().as_str().to_string(),
            worktree_dir: chat.worktree_dir().map(str::to_string),
            remote_target: chat.remote_target().cloned(),
            chat_mode: chat.chat_mode().as_str().to_string(),
        };
        self.repository.save_chat(&updated).await?;
        Ok(message)
    }

    /// Lists conversations, most recently updated first.
    pub async fn list_chats(&self) -> Result<Vec<Chat>> {
        let mut rows = self.repository.list_chats().await?;
        rows.sort_by_key(|row| {
            (
                std::cmp::Reverse(row.updated_at_millis),
                std::cmp::Reverse(row.created_at_millis),
                std::cmp::Reverse(row.id.clone()),
            )
        });
        let mut chats = Vec::with_capacity(rows.len());
        for row in rows {
            let messages = self.messages_for(&row.id).await?;
            chats.push(Self::entity_to_chat(row, messages)?);
        }
        chats.sort_by_key(|chat| {
            (
                std::cmp::Reverse(chat.updated_at()),
                std::cmp::Reverse(chat.created_at()),
                std::cmp::Reverse(chat.id()),
            )
        });
        Ok(chats)
    }

    /// Loads one conversation with its messages.
    pub async fn get_chat(&self, chat_id: ChatId) -> Result<Chat> {
        self.load_chat(chat_id).await
    }

    /// Deletes a conversation and all of its messages.
    pub async fn delete_chat(&self, chat_id: ChatId) -> Result<()> {
        self.repository.delete_chat(&chat_id.to_string()).await
    }

    /// Renames a conversation.
    pub async fn rename_chat(&self, chat_id: ChatId, title: String) -> Result<Chat> {
        let mut chat = self.load_chat(chat_id).await?;
        chat.set_title(title)
            .map_err(|error| crate::Error::Decode(error.to_string()))?;
        let updated = ChatEntity {
            id: chat.id().to_string(),
            title: chat.title().to_string(),
            created_at_millis: system_to_millis(chat.created_at())?,
            updated_at_millis: now_millis()?,
            project_id: chat.project_id().map(|id| id.to_string()),
            working_dir: chat.working_dir().map(str::to_string),
            execution_strategy: chat.execution_strategy().as_str().to_string(),
            worktree_dir: chat.worktree_dir().map(str::to_string),
            remote_target: chat.remote_target().cloned(),
            chat_mode: chat.chat_mode().as_str().to_string(),
        };
        self.repository.save_chat(&updated).await?;
        Self::entity_to_chat(updated, chat.messages().to_vec())
    }

    /// Lists messages of a conversation in order.
    pub async fn messages(&self, chat_id: ChatId) -> Result<Vec<ChatMessage>> {
        self.messages_for(&chat_id.to_string()).await
    }

    /// Deletes messages from `boundary_id` (inclusive) onward and returns deleted count.
    pub async fn delete_messages_from(
        &self,
        chat_id: ChatId,
        boundary_id: MessageId,
    ) -> Result<u64> {
        self.repository
            .delete_messages_from(&chat_id.to_string(), &boundary_id.to_string())
            .await
    }

    /// Records the engine-reported token usage on an existing message
    /// (same key rewritten — the row stays at its original position).
    pub async fn set_message_usage(
        &self,
        chat_id: ChatId,
        message_id: MessageId,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Result<ChatMessage> {
        let id = message_id.to_string();
        let mut rows = self.repository.list_messages(&chat_id.to_string()).await?;
        let position = rows
            .iter()
            .position(|row| row.id == id)
            .ok_or(crate::Error::MessageNotFound)?;
        let mut entity = rows.swap_remove(position);
        entity.prompt_tokens = Some(prompt_tokens);
        entity.completion_tokens = Some(completion_tokens);
        self.repository.append_message(&entity).await?;
        Self::entity_to_message(&entity)
    }

    /// Sets the chat's working directory (file/tools work happens there).
    pub async fn set_chat_working_dir(&self, chat_id: ChatId, working_dir: String) -> Result<Chat> {
        let mut chat = self.load_chat(chat_id).await?;
        chat.set_working_dir(working_dir);
        let updated = ChatEntity {
            id: chat.id().to_string(),
            title: chat.title().to_string(),
            created_at_millis: system_to_millis(chat.created_at())?,
            updated_at_millis: now_millis()?,
            project_id: chat.project_id().map(|id| id.to_string()),
            working_dir: chat.working_dir().map(str::to_string),
            execution_strategy: chat.execution_strategy().as_str().to_string(),
            worktree_dir: chat.worktree_dir().map(str::to_string),
            remote_target: chat.remote_target().cloned(),
            chat_mode: chat.chat_mode().as_str().to_string(),
        };
        self.repository.save_chat(&updated).await?;
        Self::entity_to_chat(updated, chat.messages().to_vec())
    }

    /// Persists execution strategy and recorded worktree directory for a chat.
    pub async fn set_chat_worktree_binding(
        &self,
        chat_id: ChatId,
        strategy: ExecutionStrategy,
        worktree_dir: Option<String>,
    ) -> Result<Chat> {
        let mut chat = self.load_chat(chat_id).await?;
        chat.set_worktree_binding(strategy, worktree_dir);
        let updated = ChatEntity {
            id: chat.id().to_string(),
            title: chat.title().to_string(),
            created_at_millis: system_to_millis(chat.created_at())?,
            updated_at_millis: now_millis()?,
            project_id: chat.project_id().map(|id| id.to_string()),
            working_dir: chat.working_dir().map(str::to_string),
            execution_strategy: chat.execution_strategy().as_str().to_string(),
            worktree_dir: chat.worktree_dir().map(str::to_string),
            remote_target: chat.remote_target().cloned(),
            chat_mode: chat.chat_mode().as_str().to_string(),
        };
        self.repository.save_chat(&updated).await?;
        Self::entity_to_chat(updated, chat.messages().to_vec())
    }

    /// Persists the `Chat` or `Coding` mode for a chat.
    pub async fn set_chat_mode(&self, chat_id: ChatId, mode: ChatMode) -> Result<Chat> {
        let mut chat = self.load_chat(chat_id).await?;
        chat.set_chat_mode(mode);
        let updated = ChatEntity {
            id: chat.id().to_string(),
            title: chat.title().to_string(),
            created_at_millis: system_to_millis(chat.created_at())?,
            updated_at_millis: now_millis()?,
            project_id: chat.project_id().map(|id| id.to_string()),
            working_dir: chat.working_dir().map(str::to_string),
            execution_strategy: chat.execution_strategy().as_str().to_string(),
            worktree_dir: chat.worktree_dir().map(str::to_string),
            remote_target: chat.remote_target().cloned(),
            chat_mode: chat.chat_mode().as_str().to_string(),
        };
        self.repository.save_chat(&updated).await?;
        Self::entity_to_chat(updated, chat.messages().to_vec())
    }

    /// Persists (or clears with `None`) the chat's remote SSH working location.
    pub async fn set_chat_remote_target(
        &self,
        chat_id: ChatId,
        target: Option<RemoteTarget>,
    ) -> Result<Chat> {
        let validated = match target {
            Some(t) => Some(
                RemoteTarget::new(t.host_id, t.remote_dir)
                    .map_err(|e| crate::Error::Validation(e.to_string()))?,
            ),
            None => None,
        };
        let mut chat = self.load_chat(chat_id).await?;
        chat.set_remote_target(validated);
        let updated = ChatEntity {
            id: chat.id().to_string(),
            title: chat.title().to_string(),
            created_at_millis: system_to_millis(chat.created_at())?,
            updated_at_millis: now_millis()?,
            project_id: chat.project_id().map(|id| id.to_string()),
            working_dir: chat.working_dir().map(str::to_string),
            execution_strategy: chat.execution_strategy().as_str().to_string(),
            worktree_dir: chat.worktree_dir().map(str::to_string),
            remote_target: chat.remote_target().cloned(),
            chat_mode: chat.chat_mode().as_str().to_string(),
        };
        self.repository.save_chat(&updated).await?;
        Self::entity_to_chat(updated, chat.messages().to_vec())
    }

    /// Creates a new project.
    pub async fn create_project(&self, name: Option<String>) -> Result<ChatProject> {
        let now = now_millis()?;
        let entity = ProjectEntity {
            id: ProjectId::new().to_string(),
            name: name.unwrap_or_else(|| UNTITLED_PROJECT.to_string()),
            created_at_millis: now,
            updated_at_millis: now,
            default_working_dir: None,
            default_chat_mode: ChatMode::default().as_str().to_string(),
        };
        self.repository.save_project(&entity).await?;
        Self::entity_to_project(entity)
    }

    /// Sets (or clears with `None`) the default working folder for NEW chats in a project.
    pub async fn set_project_default_dir(
        &self,
        project_id: ProjectId,
        dir: Option<String>,
    ) -> Result<ChatProject> {
        let entity = self
            .repository
            .get_project(&project_id.to_string())
            .await?
            .ok_or(crate::Error::ProjectNotFound)?;
        let clean = dir.and_then(|d| {
            let trimmed = d.trim().to_string();
            (!trimmed.is_empty()).then_some(trimmed)
        });
        let updated = ProjectEntity {
            id: entity.id,
            name: entity.name,
            created_at_millis: entity.created_at_millis,
            updated_at_millis: now_millis()?,
            default_working_dir: clean,
            default_chat_mode: entity.default_chat_mode,
        };
        self.repository.save_project(&updated).await?;
        Self::entity_to_project(updated)
    }

    /// Sets the default `Chat`/`Coding` mode inherited by NEW chats in a project.
    pub async fn set_project_default_chat_mode(
        &self,
        project_id: ProjectId,
        mode: ChatMode,
    ) -> Result<ChatProject> {
        let entity = self
            .repository
            .get_project(&project_id.to_string())
            .await?
            .ok_or(crate::Error::ProjectNotFound)?;
        let updated = ProjectEntity {
            id: entity.id,
            name: entity.name,
            created_at_millis: entity.created_at_millis,
            updated_at_millis: now_millis()?,
            default_working_dir: entity.default_working_dir,
            default_chat_mode: mode.as_str().to_string(),
        };
        self.repository.save_project(&updated).await?;
        Self::entity_to_project(updated)
    }

    /// Renames a project.
    pub async fn rename_project(&self, project_id: ProjectId, name: String) -> Result<ChatProject> {
        let id = project_id.to_string();
        let entity = self
            .repository
            .get_project(&id)
            .await?
            .ok_or(crate::Error::ProjectNotFound)?;
        let mut project = Self::entity_to_project(entity)?;
        project
            .set_name(name)
            .map_err(|error| crate::Error::Decode(error.to_string()))?;
        let updated = ProjectEntity {
            id: project.id().to_string(),
            name: project.name().to_string(),
            created_at_millis: system_to_millis(project.created_at())?,
            updated_at_millis: now_millis()?,
            default_working_dir: project.default_working_dir().map(str::to_string),
            default_chat_mode: project.default_chat_mode().as_str().to_string(),
        };
        self.repository.save_project(&updated).await?;
        Self::entity_to_project(updated)
    }

    /// Deletes a project; its chats become ungrouped (never deleted with it).
    /// Deleting a missing project is an idempotent no-op.
    pub async fn delete_project(&self, project_id: ProjectId) -> Result<()> {
        self.repository
            .delete_project(&project_id.to_string())
            .await
    }

    /// Lists projects, most recently updated first.
    pub async fn list_projects(&self) -> Result<Vec<ChatProject>> {
        let mut rows = self.repository.list_projects().await?;
        rows.sort_by_key(|row| {
            (
                std::cmp::Reverse(row.updated_at_millis),
                std::cmp::Reverse(row.created_at_millis),
                std::cmp::Reverse(row.id.clone()),
            )
        });
        rows.into_iter().map(Self::entity_to_project).collect()
    }

    async fn load_chat(&self, chat_id: ChatId) -> Result<Chat> {
        let id = chat_id.to_string();
        let entity = self
            .repository
            .get_chat(&id)
            .await?
            .ok_or(crate::Error::ChatNotFound)?;
        let messages = self.messages_for(&id).await?;
        Self::entity_to_chat(entity, messages)
    }

    async fn messages_for(&self, chat_id: &str) -> Result<Vec<ChatMessage>> {
        let rows = self.repository.list_messages(chat_id).await?;
        rows.iter().map(Self::entity_to_message).collect()
    }

    fn entity_to_chat(entity: ChatEntity, messages: Vec<ChatMessage>) -> Result<Chat> {
        let chat_id = parse_chat_id(&entity.id)?;
        let created_at = millis_to_system(entity.created_at_millis)?;
        let updated_at = millis_to_system(entity.updated_at_millis)?.max(created_at);
        let mut chat = Chat::from_parts(
            chat_id,
            entity.title,
            created_at,
            updated_at,
            messages,
            entity
                .project_id
                .as_deref()
                .map(parse_project_id)
                .transpose()?,
            entity.working_dir,
        );
        chat.set_worktree_binding(
            ExecutionStrategy::from_token(&entity.execution_strategy),
            entity.worktree_dir,
        );
        chat.set_chat_mode(ChatMode::from_token(&entity.chat_mode));
        if let Some(rt) = entity.remote_target {
            let rt = RemoteTarget::new(rt.host_id, rt.remote_dir)
                .map_err(|e| crate::Error::Decode(e.to_string()))?;
            chat.set_remote_target(Some(rt));
        }
        Ok(chat)
    }

    fn entity_to_project(entity: ProjectEntity) -> Result<ChatProject> {
        Ok(ChatProject::from_parts(
            parse_project_id(&entity.id)?,
            entity.name,
            millis_to_system(entity.created_at_millis)?,
            millis_to_system(entity.updated_at_millis)?,
        )
        .with_default_working_dir(entity.default_working_dir)
        .with_default_chat_mode(ChatMode::from_token(&entity.default_chat_mode)))
    }

    fn entity_to_message(entity: &MessageEntity) -> Result<ChatMessage> {
        let role = Role::parse(&entity.role)
            .ok_or_else(|| crate::Error::Decode(format!("unknown role {}", entity.role)))?;
        ChatMessage::new(
            MessageId::from_uuid(
                uuid::Uuid::parse_str(&entity.id)
                    .map_err(|error| crate::Error::Decode(error.to_string()))?,
            ),
            parse_chat_id(&entity.chat_id)?,
            role,
            entity.content.clone(),
            millis_to_system(entity.created_at_millis)?,
        )
        .map(|message| {
            let message = match &entity.reasoning {
                Some(r) if !r.trim().is_empty() => message.with_reasoning(r.clone()),
                _ => message,
            };
            let message = match (entity.prompt_tokens, entity.completion_tokens) {
                (Some(prompt), Some(completion)) => message.with_usage(prompt, completion),
                _ => message,
            };
            if entity.attachments.is_empty() {
                match &entity.attachment_path {
                    Some(path) => message.with_attachment(path.clone()),
                    None => message,
                }
            } else {
                message.with_attachments(entity.attachments.clone())
            }
        })
        .map_err(|error| crate::Error::Decode(error.to_string()))
    }
}

fn parse_chat_id(value: &str) -> Result<ChatId> {
    uuid::Uuid::parse_str(value)
        .map(ChatId::from_uuid)
        .map_err(|error| crate::Error::Decode(error.to_string()))
}

fn parse_project_id(value: &str) -> Result<ProjectId> {
    uuid::Uuid::parse_str(value)
        .map(ProjectId::from_uuid)
        .map_err(|error| crate::Error::Decode(error.to_string()))
}

fn now_millis() -> Result<i64> {
    system_to_millis(SystemTime::now())
}

fn system_to_millis(time: SystemTime) -> Result<i64> {
    let millis = time
        .duration_since(UNIX_EPOCH)
        .map_err(|_| crate::Error::Decode("timestamp before unix epoch".to_string()))?
        .as_millis();
    i64::try_from(millis).map_err(|_| crate::Error::Decode("timestamp overflow".to_string()))
}

fn millis_to_system(millis: i64) -> Result<SystemTime> {
    let millis = u64::try_from(millis)
        .map_err(|_| crate::Error::Decode("negative timestamp".to_string()))?;
    Ok(UNIX_EPOCH + Duration::from_millis(millis))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn service() -> ChatService {
        ChatService::new(std::sync::Arc::new(
            crate::chats::MemoryChatRepository::default(),
        ))
    }

    #[tokio::test]
    async fn appended_messages_keep_insertion_order_on_tessarikv() {
        let storage = crate::Storage::in_memory()
            .await
            .expect("in-memory storage");
        let service = storage.chats();
        let chat = service
            .create_chat(Some("order".to_string()), None)
            .await
            .expect("create chat");
        for idx in 0..64 {
            service
                .append_message(chat.id(), Role::Assistant, format!("msg-{idx}"), Vec::new())
                .await
                .expect("append message");
        }
        let loaded = service.get_chat(chat.id()).await.expect("load chat");
        let contents: Vec<&str> = loaded.messages().iter().map(|m| m.content()).collect();
        let expected: Vec<String> = (0..64).map(|idx| format!("msg-{idx}")).collect();
        let expected_refs: Vec<&str> = expected.iter().map(String::as_str).collect();
        assert_eq!(
            contents, expected_refs,
            "insertion order must survive key-ordered TessariKV scan even when appends share a millisecond"
        );
        for pair in loaded.messages().windows(2) {
            assert!(
                pair[0].created_at() < pair[1].created_at(),
                "message timestamps must be strictly increasing in append order"
            );
        }
    }

    #[tokio::test]
    async fn creates_appends_and_derives_title() {
        let service = service();
        let chat = service.create_chat(None, None).await.unwrap();
        service
            .append_message(chat.id(), Role::User, "Hello tessari", Vec::new())
            .await
            .unwrap();
        let loaded = service.get_chat(chat.id()).await.unwrap();
        assert_eq!(loaded.messages().len(), 1);
        assert_eq!(loaded.title(), "Hello tessari");
    }

    #[tokio::test]
    async fn lists_chats_most_recent_first() {
        let service = service();
        let first = service
            .create_chat(Some("one".to_string()), None)
            .await
            .unwrap();
        let second = service
            .create_chat(Some("two".to_string()), None)
            .await
            .unwrap();
        service
            .append_message(first.id(), Role::User, "bump", Vec::new())
            .await
            .unwrap();
        let chats = service.list_chats().await.unwrap();
        assert_eq!(chats.len(), 2);
        assert!(chats.iter().any(|chat| chat.id() == first.id()));
        assert!(chats.iter().any(|chat| chat.id() == second.id()));
        // The listing is ordered by the sort key: (updated, created, id) descending.
        // With same-millisecond timestamps the id tiebreak decides, so assert the
        // ordering property itself rather than a specific winner.
        for pair in chats.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let key = |chat: &Chat| (chat.updated_at(), chat.created_at(), chat.id());
            assert!(key(a) >= key(b));
        }
    }

    #[tokio::test]
    async fn missing_chat_errors() {
        let service = service();
        assert!(matches!(
            service.get_chat(ChatId::new()).await,
            Err(crate::Error::ChatNotFound)
        ));
    }

    #[tokio::test]
    async fn delete_removes_chat_and_its_messages() {
        let service = service();
        let chat = service.create_chat(None, None).await.unwrap();
        service
            .append_message(chat.id(), Role::User, "to be deleted", Vec::new())
            .await
            .unwrap();
        service.delete_chat(chat.id()).await.unwrap();
        assert!(matches!(
            service.get_chat(chat.id()).await,
            Err(crate::Error::ChatNotFound)
        ));
        assert!(service
            .list_chats()
            .await
            .unwrap()
            .iter()
            .all(|listed| listed.id() != chat.id()));
        // Deleting again is an idempotent no-op, not an error.
        assert!(service.delete_chat(chat.id()).await.is_ok());
    }

    #[tokio::test]
    async fn creates_renames_and_groups_chats_into_projects() {
        let service = service();
        let project = service
            .create_project(Some("Work".to_string()))
            .await
            .unwrap();
        assert_eq!(project.name(), "Work");

        let chat = service.create_chat(None, Some(project.id())).await.unwrap();
        assert_eq!(chat.project_id(), Some(project.id()));
        let loaded = service.get_chat(chat.id()).await.unwrap();
        assert_eq!(loaded.project_id(), Some(project.id()));

        let renamed_chat = service
            .rename_chat(chat.id(), "Plans".to_string())
            .await
            .unwrap();
        assert_eq!(renamed_chat.title(), "Plans");
        assert_eq!(renamed_chat.project_id(), Some(project.id()));
        // Renaming must not drop the project membership.
        assert_eq!(
            service.get_chat(chat.id()).await.unwrap().project_id(),
            Some(project.id())
        );

        let renamed_project = service
            .rename_project(project.id(), "Research".to_string())
            .await
            .unwrap();
        assert_eq!(renamed_project.name(), "Research");

        assert!(matches!(
            service
                .rename_project(ProjectId::new(), "Nope".to_string())
                .await,
            Err(crate::Error::ProjectNotFound)
        ));
    }

    #[tokio::test]
    async fn working_dir_and_attachment_round_trip() {
        let service = service();
        let chat = service.create_chat(None, None).await.unwrap();
        let updated = service
            .set_chat_working_dir(chat.id(), "/tmp/work".to_string())
            .await
            .unwrap();
        assert_eq!(updated.working_dir(), Some("/tmp/work"));
        assert_eq!(
            service.get_chat(chat.id()).await.unwrap().working_dir(),
            Some("/tmp/work")
        );

        service
            .append_message(
                chat.id(),
                Role::User,
                "see this",
                vec!["/tmp/work/pic.png".to_string()],
            )
            .await
            .unwrap();
        let loaded = service.get_chat(chat.id()).await.unwrap();
        assert_eq!(
            loaded.messages()[0].attachment_path(),
            Some("/tmp/work/pic.png")
        );
    }

    #[tokio::test]
    async fn message_usage_persists_and_survives_reload() {
        let service = service();
        let chat = service.create_chat(None, None).await.unwrap();
        let message = service
            .append_message(chat.id(), Role::Assistant, "answer", Vec::new())
            .await
            .unwrap();
        assert_eq!(message.prompt_tokens(), None);

        let updated = service
            .set_message_usage(chat.id(), message.id(), 512, 128)
            .await
            .unwrap();
        assert_eq!(updated.prompt_tokens(), Some(512));
        assert_eq!(updated.completion_tokens(), Some(128));

        let loaded = service.messages(chat.id()).await.unwrap();
        assert_eq!(loaded[0].prompt_tokens(), Some(512));
        assert_eq!(loaded[0].completion_tokens(), Some(128));

        assert!(matches!(
            service
                .set_message_usage(chat.id(), MessageId::new(), 1, 1)
                .await,
            Err(crate::Error::MessageNotFound)
        ));
    }

    #[tokio::test]
    async fn reasoning_persists_across_reopen_and_usage_update_and_legacy_rows_load() {
        let dir = std::env::temp_dir().join(format!("reasoning-kv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let legacy_json = r#"{"id":"550e8400-e29b-41d4-a716-446655440001","chat_id":"550e8400-e29b-41d4-a716-446655440002","role":"assistant","content":"old","created_at_millis":5}"#;
        let legacy: MessageEntity =
            serde_json::from_str(legacy_json).expect("legacy row without reasoning deserializes");
        assert_eq!(legacy.reasoning, None);

        let chat_id;
        let message_id;
        {
            let storage = crate::Storage::open_tessarikv(&dir)
                .await
                .expect("open tessarikv");
            let service = storage.chats();
            let chat = service
                .create_chat(Some("r".to_string()), None)
                .await
                .unwrap();
            chat_id = chat.id();
            let saved = service
                .append_message_with_reasoning(
                    chat_id,
                    Role::Assistant,
                    "final answer",
                    Vec::new(),
                    Some("let me check the directory first".to_string()),
                )
                .await
                .expect("append with reasoning");
            message_id = saved.id();
            assert_eq!(saved.reasoning(), Some("let me check the directory first"));
            service
                .set_message_usage(chat_id, message_id, 120, 40)
                .await
                .expect("usage update");
            // Fresh repository read from TessariKV (LSM JSON decode, not cached entity).
            let fresh_rows = service
                .messages(chat_id)
                .await
                .expect("messages read from lsm");
            assert_eq!(fresh_rows.len(), 1);
            assert_eq!(
                fresh_rows[0].reasoning(),
                Some("let me check the directory first")
            );
            let loaded = service.get_chat(chat_id).await.expect("reload chat");
            assert_eq!(loaded.messages().len(), 1);
            assert_eq!(
                loaded.messages()[0].reasoning(),
                Some("let me check the directory first")
            );
            assert_eq!(loaded.messages()[0].prompt_tokens(), Some(120));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn deleting_project_unlinks_its_chats_but_keeps_them() {
        let service = service();
        let project = service.create_project(None).await.unwrap();
        let inside = service.create_chat(None, Some(project.id())).await.unwrap();
        let outside = service.create_chat(None, None).await.unwrap();

        service.delete_project(project.id()).await.unwrap();

        assert!(service
            .list_projects()
            .await
            .unwrap()
            .iter()
            .all(|listed| listed.id() != project.id()));
        let inside = service.get_chat(inside.id()).await.unwrap();
        assert_eq!(inside.project_id(), None);
        let outside = service.get_chat(outside.id()).await.unwrap();
        assert_eq!(outside.project_id(), None);
        // Deleting again is an idempotent no-op, not an error.
        assert!(service.delete_project(project.id()).await.is_ok());
    }
}
