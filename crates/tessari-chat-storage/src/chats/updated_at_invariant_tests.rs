//! W1 TDD RED test: `updated_at` never precedes `created_at` (epoch `updated_at` guard).

use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use tessari_chat_types::ChatId;

use super::entity::ChatEntity;
use super::repository::ChatRepository;
use super::service::ChatService;
use super::MemoryChatRepository;

#[tokio::test]
async fn w1ux_epoch_updated_at_falls_back_to_created_at() {
    let repo = Arc::new(MemoryChatRepository::default());
    let service = ChatService::new(repo.clone());
    let id = ChatId::new();
    let created_ms = 1_798_000_000_000_i64;
    let entity = ChatEntity {
        id: id.to_string(),
        title: "invariant chat".to_string(),
        created_at_millis: created_ms,
        updated_at_millis: 0,
        project_id: None,
        working_dir: None,
        execution_strategy: "local".to_string(),
        chat_mode: "chat".to_string(),
        worktree_dir: None,
        remote_target: None,
    };
    repo.save_chat(&entity).await.expect("save chat row");
    let loaded = service.get_chat(id).await.expect("load chat");
    let created =
        UNIX_EPOCH + Duration::from_millis(u64::try_from(created_ms).expect("positive created ms"));
    assert_eq!(loaded.created_at(), created);
    assert!(
        loaded.updated_at() >= created,
        "updated_at must never precede created_at; updated_at={:?} created_at={:?}",
        loaded.updated_at(),
        loaded.created_at()
    );
}
