//! In-memory repository backend (process-lifetime data).

use std::collections::HashMap;
use std::sync::Mutex;

use async_trait::async_trait;

use super::{ChatEntity, ChatRepository, MessageEntity, ProjectEntity};
use crate::Result;

#[derive(Default)]
pub(crate) struct MemoryChatRepository {
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    chats: HashMap<String, ChatEntity>,
    /// Chat id -> ordered message rows.
    messages: HashMap<String, Vec<MessageEntity>>,
    projects: HashMap<String, ProjectEntity>,
}

#[async_trait]
impl ChatRepository for MemoryChatRepository {
    async fn save_chat(&self, chat: &ChatEntity) -> Result<()> {
        self.state
            .lock()
            .expect("memory repository poisoned")
            .chats
            .insert(chat.id.clone(), chat.clone());
        Ok(())
    }

    async fn get_chat(&self, id: &str) -> Result<Option<ChatEntity>> {
        Ok(self
            .state
            .lock()
            .expect("memory repository poisoned")
            .chats
            .get(id)
            .cloned())
    }

    async fn list_chats(&self) -> Result<Vec<ChatEntity>> {
        Ok(self
            .state
            .lock()
            .expect("memory repository poisoned")
            .chats
            .values()
            .cloned()
            .collect())
    }

    async fn append_message(&self, message: &MessageEntity) -> Result<()> {
        let mut state = self.state.lock().expect("memory repository poisoned");
        let rows = state.messages.entry(message.chat_id.clone()).or_default();
        // Upsert by id (same contract as the key-based TessariKV put): a
        // rewritten row replaces its previous version, never duplicates.
        match rows.iter_mut().find(|row| row.id == message.id) {
            Some(slot) => *slot = message.clone(),
            None => rows.push(message.clone()),
        }
        Ok(())
    }

    async fn delete_messages_from(&self, chat_id: &str, boundary_message_id: &str) -> Result<u64> {
        let mut state = self.state.lock().expect("memory repository poisoned");
        let Some(rows) = state.messages.get_mut(chat_id) else {
            return Ok(0);
        };
        let Some(pos) = rows.iter().position(|row| row.id == boundary_message_id) else {
            return Ok(0);
        };
        let removed = rows.len().saturating_sub(pos);
        rows.truncate(pos);
        u64::try_from(removed).map_err(|e| crate::Error::Decode(e.to_string()))
    }

    async fn delete_chat(&self, chat_id: &str) -> Result<()> {
        let mut state = self.state.lock().expect("memory repository poisoned");
        state.chats.remove(chat_id);
        state.messages.remove(chat_id);
        Ok(())
    }

    async fn list_messages(&self, chat_id: &str) -> Result<Vec<MessageEntity>> {
        Ok(self
            .state
            .lock()
            .expect("memory repository poisoned")
            .messages
            .get(chat_id)
            .cloned()
            .unwrap_or_default())
    }

    async fn save_project(&self, project: &ProjectEntity) -> Result<()> {
        self.state
            .lock()
            .expect("memory repository poisoned")
            .projects
            .insert(project.id.clone(), project.clone());
        Ok(())
    }

    async fn get_project(&self, id: &str) -> Result<Option<ProjectEntity>> {
        Ok(self
            .state
            .lock()
            .expect("memory repository poisoned")
            .projects
            .get(id)
            .cloned())
    }

    async fn list_projects(&self) -> Result<Vec<ProjectEntity>> {
        Ok(self
            .state
            .lock()
            .expect("memory repository poisoned")
            .projects
            .values()
            .cloned()
            .collect())
    }

    async fn delete_project(&self, project_id: &str) -> Result<()> {
        let mut state = self.state.lock().expect("memory repository poisoned");
        state.projects.remove(project_id);
        for chat in state.chats.values_mut() {
            if chat.project_id.as_deref() == Some(project_id) {
                chat.project_id = None;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tessari_chat_core::chats::ExecutionStrategy;

    fn entity(id: &str) -> ChatEntity {
        ChatEntity {
            id: id.to_string(),
            title: "t".to_string(),
            created_at_millis: 1,
            updated_at_millis: 1,
            project_id: None,
            working_dir: None,
            execution_strategy: ExecutionStrategy::default().as_str().to_string(),
            chat_mode: "chat".to_string(),
            worktree_dir: None,
            remote_target: None,
        }
    }

    #[tokio::test]
    async fn round_trips_chats_and_messages() {
        let repo = MemoryChatRepository::default();
        repo.save_chat(&entity("a")).await.unwrap();
        assert_eq!(repo.get_chat("a").await.unwrap().unwrap().id, "a");
        assert!(repo.get_chat("missing").await.unwrap().is_none());

        let message = MessageEntity {
            id: "m1".to_string(),
            chat_id: "a".to_string(),
            role: "user".to_string(),
            content: "hi".to_string(),
            attachment_path: None,
            attachments: Vec::new(),
            prompt_tokens: None,
            completion_tokens: None,
            reasoning: None,
            created_at_millis: 2,
        };
        repo.append_message(&message).await.unwrap();
        let messages = repo.list_messages("a").await.unwrap();
        assert_eq!(messages.len(), 1);
        assert!(repo.list_messages("other").await.unwrap().is_empty());
    }
}
