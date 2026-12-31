//! TessariKV repository backend (durable, survives restarts).

use tessari_chat_constants::{
    CHATS_KEYSPACE, MESSAGES_KEYSPACE, PROJECTS_KEYSPACE, SCAN_PAGE_LIMIT,
};
use tessarikv::{Db, ReadOptions, ScanPage, WriteBatch, WriteOptions};

use super::{ChatEntity, ChatRepository, MessageEntity, ProjectEntity};
use crate::Result;

const CHAT_KEY_PREFIX: &[u8] = b"chat/";
const MESSAGE_KEY_PREFIX: &[u8] = b"msg/";
const PROJECT_KEY_PREFIX: &[u8] = b"proj/";

/// Repository over a TessariKV database.
pub(crate) struct TessariKvChatRepository {
    db: std::sync::Arc<Db>,
    chats: tessarikv::KeyspaceId,
    messages: tessarikv::KeyspaceId,
    projects: tessarikv::KeyspaceId,
}

impl TessariKvChatRepository {
    /// Resolves keyspaces once at open (they are named at every open).
    pub(crate) async fn new(db: std::sync::Arc<Db>) -> Result<Self> {
        let chats = db.keyspace(CHATS_KEYSPACE).ok_or_else(|| {
            crate::Error::Engine(format!("{CHATS_KEYSPACE} keyspace missing at open"))
        })?;
        let messages = db.keyspace(MESSAGES_KEYSPACE).ok_or_else(|| {
            crate::Error::Engine(format!("{MESSAGES_KEYSPACE} keyspace missing at open"))
        })?;
        let projects = db.keyspace(PROJECTS_KEYSPACE).ok_or_else(|| {
            crate::Error::Engine(format!("{PROJECTS_KEYSPACE} keyspace missing at open"))
        })?;
        Ok(Self {
            db,
            chats,
            messages,
            projects,
        })
    }

    fn chat_key(id: &str) -> Vec<u8> {
        let mut key = CHAT_KEY_PREFIX.to_vec();
        key.extend_from_slice(id.as_bytes());
        key
    }

    fn project_key(id: &str) -> Vec<u8> {
        let mut key = PROJECT_KEY_PREFIX.to_vec();
        key.extend_from_slice(id.as_bytes());
        key
    }

    fn message_key(entity: &MessageEntity) -> Result<Vec<u8>> {
        let millis = u64::try_from(entity.created_at_millis)
            .map_err(|_| crate::Error::Decode("negative message timestamp".to_string()))?;
        let chat = parse_uuid(&entity.chat_id)?;
        let id = parse_uuid(&entity.id)?;
        let mut key = MESSAGE_KEY_PREFIX.to_vec();
        key.extend_from_slice(&chat);
        key.extend_from_slice(&millis.to_be_bytes());
        key.extend_from_slice(&id);
        Ok(key)
    }

    fn message_prefix(chat_id: &str) -> Result<Vec<u8>> {
        let chat = parse_uuid(chat_id)?;
        let mut prefix = MESSAGE_KEY_PREFIX.to_vec();
        prefix.extend_from_slice(&chat);
        Ok(prefix)
    }

    async fn put(
        &self,
        keyspace: tessarikv::KeyspaceId,
        key: Vec<u8>,
        value: Vec<u8>,
    ) -> Result<()> {
        let mut batch = WriteBatch::new();
        batch
            .put(keyspace, &key, &value)
            .map_err(|error| crate::Error::Engine(error.to_string()))?;
        // Default WriteOptions carry Durability::Sync: an acknowledged write survives a crash.
        self.db.write(&batch, &WriteOptions::default()).await?;
        Ok(())
    }

    async fn scan_prefix(
        &self,
        keyspace: tessarikv::KeyspaceId,
        prefix: Vec<u8>,
    ) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let mut entries = Vec::new();
        let mut start = prefix.clone();
        loop {
            let ScanPage {
                entries: page,
                next,
            } = self
                .db
                .scan(
                    keyspace,
                    &start,
                    None,
                    SCAN_PAGE_LIMIT,
                    &ReadOptions::default(),
                )
                .await?;
            let last = page.last().map(|(key, _)| key.clone());
            entries.extend(page);
            match next {
                Some(next) => start = next,
                None => break,
            }
            if last.as_deref() == Some(start.as_slice()) {
                break;
            }
        }
        Ok(entries
            .into_iter()
            .filter(|(key, _)| key.starts_with(&prefix))
            .collect())
    }
}

fn parse_uuid(value: &str) -> Result<[u8; 16]> {
    let bytes = uuid::Uuid::parse_str(value)
        .map_err(|error| crate::Error::Decode(format!("bad uuid {value}: {error}")))?;
    Ok(*bytes.as_bytes())
}

fn encode<T: serde::Serialize>(value: &T) -> Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(|error| crate::Error::Decode(error.to_string()))
}

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|error| crate::Error::Decode(error.to_string()))
}

#[async_trait::async_trait]
impl ChatRepository for TessariKvChatRepository {
    async fn save_chat(&self, chat: &ChatEntity) -> Result<()> {
        self.put(self.chats, Self::chat_key(&chat.id), encode(chat)?)
            .await
    }

    async fn get_chat(&self, id: &str) -> Result<Option<ChatEntity>> {
        match self
            .db
            .get(self.chats, &Self::chat_key(id), &ReadOptions::default())
            .await?
        {
            Some(bytes) => Ok(Some(decode(&bytes)?)),
            None => Ok(None),
        }
    }

    async fn list_chats(&self) -> Result<Vec<ChatEntity>> {
        let rows = self
            .scan_prefix(self.chats, CHAT_KEY_PREFIX.to_vec())
            .await?;
        rows.iter()
            .map(|(_, value)| decode::<ChatEntity>(value))
            .collect()
    }

    async fn append_message(&self, message: &MessageEntity) -> Result<()> {
        self.put(self.messages, Self::message_key(message)?, encode(message)?)
            .await
    }

    async fn delete_messages_from(&self, chat_id: &str, boundary_message_id: &str) -> Result<u64> {
        let rows = self
            .scan_prefix(self.messages, Self::message_prefix(chat_id)?)
            .await?;
        let mut batch = WriteBatch::new();
        let mut removing = false;
        let mut removed: u64 = 0;
        for (key, value) in &rows {
            let entity: MessageEntity = decode(value)?;
            if entity.id == boundary_message_id {
                removing = true;
            }
            if removing {
                batch
                    .delete(self.messages, key)
                    .map_err(|error| crate::Error::Engine(error.to_string()))?;
                removed = removed.saturating_add(1);
            }
        }
        if removed > 0 {
            self.db.write(&batch, &WriteOptions::default()).await?;
        }
        Ok(removed)
    }

    async fn delete_chat(&self, chat_id: &str) -> Result<()> {
        // One atomic batch: the chat row plus every message row under its
        // prefix, so a crash mid-delete never leaves half a conversation.
        let mut batch = WriteBatch::new();
        batch
            .delete(self.chats, &Self::chat_key(chat_id))
            .map_err(|error| crate::Error::Engine(error.to_string()))?;
        let prefix = Self::message_prefix(chat_id)?;
        let mut end = prefix.clone();
        // Message keys are msg/<16-byte chat uuid>/<8-byte millis>/<16-byte id>;
        // keys sharing the uuid sit inside [prefix, prefix + 0xff * 16].
        end.extend_from_slice(&[0xff_u8; 16]);
        batch
            .delete_range(self.messages, &prefix, &end)
            .map_err(|error| crate::Error::Engine(error.to_string()))?;
        self.db.write(&batch, &WriteOptions::default()).await?;
        Ok(())
    }

    async fn list_messages(&self, chat_id: &str) -> Result<Vec<MessageEntity>> {
        let rows = self
            .scan_prefix(self.messages, Self::message_prefix(chat_id)?)
            .await?;
        rows.iter()
            .map(|(_, value)| decode::<MessageEntity>(value))
            .collect()
    }

    async fn save_project(&self, project: &ProjectEntity) -> Result<()> {
        self.put(
            self.projects,
            Self::project_key(&project.id),
            encode(project)?,
        )
        .await
    }

    async fn get_project(&self, id: &str) -> Result<Option<ProjectEntity>> {
        match self
            .db
            .get(
                self.projects,
                &Self::project_key(id),
                &ReadOptions::default(),
            )
            .await?
        {
            Some(bytes) => Ok(Some(decode(&bytes)?)),
            None => Ok(None),
        }
    }

    async fn list_projects(&self) -> Result<Vec<ProjectEntity>> {
        let rows = self
            .scan_prefix(self.projects, PROJECT_KEY_PREFIX.to_vec())
            .await?;
        rows.iter()
            .map(|(_, value)| decode::<ProjectEntity>(value))
            .collect()
    }

    async fn delete_project(&self, project_id: &str) -> Result<()> {
        // One atomic batch: the project row plus every chat row that points at
        // it (rewritten without the project), so a crash mid-delete never
        // leaves a chat bound to a project that no longer exists.
        let rows = self
            .scan_prefix(self.chats, CHAT_KEY_PREFIX.to_vec())
            .await?;
        let mut batch = WriteBatch::new();
        for (_, value) in &rows {
            let mut chat = decode::<ChatEntity>(value)?;
            if chat.project_id.as_deref() == Some(project_id) {
                chat.project_id = None;
                batch
                    .put(self.chats, &Self::chat_key(&chat.id), &encode(&chat)?)
                    .map_err(|error| crate::Error::Engine(error.to_string()))?;
            }
        }
        batch
            .delete(self.projects, &Self::project_key(project_id))
            .map_err(|error| crate::Error::Engine(error.to_string()))?;
        // Default WriteOptions carry Durability::Sync: an acknowledged write survives a crash.
        self.db.write(&batch, &WriteOptions::default()).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHAT_UUID: &str = "550e8400-e29b-41d4-a716-446655440000";

    fn make(millis: i64, id: &str) -> MessageEntity {
        MessageEntity {
            id: id.to_string(),
            chat_id: CHAT_UUID.to_string(),
            role: "user".to_string(),
            content: String::new(),
            attachment_path: None,
            attachments: Vec::new(),
            prompt_tokens: None,
            completion_tokens: None,
            reasoning: None,
            created_at_millis: millis,
        }
    }

    #[test]
    fn message_key_orders_by_time_within_chat() {
        let earlier =
            TessariKvChatRepository::message_key(&make(1, "550e8400-e29b-41d4-a716-446655440001"))
                .unwrap();
        let later =
            TessariKvChatRepository::message_key(&make(2, "550e8400-e29b-41d4-a716-446655440002"))
                .unwrap();
        assert!(earlier < later);
    }

    #[test]
    fn message_key_rejects_non_uuid_ids() {
        let mut entity = make(1, "nope");
        assert!(TessariKvChatRepository::message_key(&entity).is_err());
        entity.id = "550e8400-e29b-41d4-a716-446655440001".to_string();
        entity.chat_id = "nope".to_string();
        assert!(TessariKvChatRepository::message_key(&entity).is_err());
    }
}
