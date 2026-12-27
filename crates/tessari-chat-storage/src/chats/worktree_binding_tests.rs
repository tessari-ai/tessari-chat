//! `WT1` tests for per-chat execution strategy model and TessariKV persistence.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use tessari_chat_core::chats::{
    resolve_strategy_working_dir, Chat, ExecutionStrategy, StrategyRouteError,
};

use super::ChatEntity;
use crate::Storage;

static NEXT_TMP: AtomicU64 = AtomicU64::new(1);

fn tmp_dir(tag: &str) -> PathBuf {
    let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("tessari-wt1-{tag}-{}-{seq}", std::process::id()))
}

async fn open_disk_retry(dir: &std::path::Path) -> Storage {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut tick = tokio::time::interval(Duration::from_millis(20));
    loop {
        tick.tick().await;
        match Storage::open_tessarikv(dir).await {
            Ok(s) => return s,
            Err(e) => {
                let locked = e.to_string().contains("locked");
                assert!(locked, "non-lock reopen failure: {e}");
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "timed out waiting for locked store to reopen"
                );
            }
        }
    }
}

#[test]
fn wt1_fresh_chat_and_legacy_entity_json_default_to_local() {
    let chat = Chat::new(tessari_chat_types::ChatId::new(), SystemTime::now());
    assert_eq!(chat.execution_strategy(), ExecutionStrategy::Local);
    assert_eq!(chat.worktree_dir(), None);

    let legacy = r#"{"id":"550e8400-e29b-41d4-a716-446655440001","title":"legacy","created_at_millis":1,"updated_at_millis":2}"#;
    let entity: ChatEntity =
        serde_json::from_str(legacy).unwrap_or_else(|e| panic!("legacy chat row must decode: {e}"));
    assert_eq!(
        entity.execution_strategy, "local",
        "legacy missing field -> local"
    );
    assert_eq!(entity.worktree_dir, None);
}

#[test]
fn wt1_local_entity_json_omits_strategy_key_on_disk() {
    let entity = ChatEntity {
        id: "550e8400-e29b-41d4-a716-446655440001".to_string(),
        title: "t".to_string(),
        created_at_millis: 1,
        updated_at_millis: 1,
        project_id: None,
        working_dir: Some("/repo".to_string()),
        execution_strategy: ExecutionStrategy::Local.as_str().to_string(),
        chat_mode: "chat".to_string(),
        worktree_dir: None,
        remote_target: None,
    };
    let json = serde_json::to_string(&entity)
        .unwrap_or_else(|e| panic!("serialize ChatEntity failed: {e}"));
    assert!(
        !json.contains("execution_strategy"),
        "default local strategy stays omitted from stored row json: {json}"
    );
}

#[test]
fn wt1_resolve_strategy_working_dir_routes_and_refuses_missing() {
    assert_eq!(
        resolve_strategy_working_dir(Some("/repo/main"), ExecutionStrategy::Local, Some("/wt/a")),
        Ok(PathBuf::from("/repo/main")),
        "Local resolves to project dir even when worktree recorded"
    );
    assert_eq!(
        resolve_strategy_working_dir(
            Some("/repo/main"),
            ExecutionStrategy::Worktree,
            Some("/wt/a")
        ),
        Ok(PathBuf::from("/wt/a")),
        "Worktree resolves to worktree path"
    );
    assert_eq!(
        resolve_strategy_working_dir(Some("/repo/main"), ExecutionStrategy::Worktree, None),
        Err(StrategyRouteError::WorktreeDirMissing),
        "Worktree without worktree dir refuses explicitly"
    );
    assert_eq!(
        resolve_strategy_working_dir(None, ExecutionStrategy::Local, None),
        Err(StrategyRouteError::ProjectDirMissing),
        "Local without project dir refuses explicitly"
    );
}

#[test]
fn wt1_domain_set_worktree_binding_round_trips_and_keeps_worktree_ref_on_local_switch() {
    let mut chat = Chat::new(tessari_chat_types::ChatId::new(), SystemTime::now());
    chat.set_working_dir("/repo/main");
    chat.set_worktree_binding(
        ExecutionStrategy::Worktree,
        Some("/data/worktrees/r/c".to_string()),
    );
    assert_eq!(chat.execution_strategy(), ExecutionStrategy::Worktree);
    assert_eq!(chat.worktree_dir(), Some("/data/worktrees/r/c"));

    chat.set_worktree_binding(
        ExecutionStrategy::Local,
        chat.worktree_dir().map(str::to_string),
    );
    assert_eq!(chat.execution_strategy(), ExecutionStrategy::Local);
    assert_eq!(
        chat.working_dir(),
        Some("/repo/main"),
        "switching to Local never overwrites original project working_dir"
    );
}

#[tokio::test]
async fn wt1_worktree_binding_persists_across_real_tessarikv_reopen_and_mutations() {
    let dir = tmp_dir("reopen");
    let _ = std::fs::remove_dir_all(&dir);
    let chat_id;
    {
        let storage = Storage::open_tessarikv(&dir)
            .await
            .unwrap_or_else(|e| panic!("open tessarikv first: {e}"));
        let service = storage.chats();
        let chat = service
            .create_chat(Some("wt1 persist".to_string()), None)
            .await
            .unwrap_or_else(|e| panic!("create chat failed: {e}"));
        chat_id = chat.id();
        assert_eq!(chat.execution_strategy(), ExecutionStrategy::Local);

        let saved = service
            .set_chat_worktree_binding(
                chat_id,
                ExecutionStrategy::Worktree,
                Some("/data/worktrees/repo/chat-one".to_string()),
            )
            .await
            .unwrap_or_else(|e| panic!("set binding failed: {e}"));
        assert_eq!(saved.execution_strategy(), ExecutionStrategy::Worktree);
        assert_eq!(saved.worktree_dir(), Some("/data/worktrees/repo/chat-one"));
    }
    {
        let storage = open_disk_retry(&dir).await;
        let service = storage.chats();
        let loaded = service
            .get_chat(chat_id)
            .await
            .unwrap_or_else(|e| panic!("get chat after reopen failed: {e}"));
        assert_eq!(loaded.execution_strategy(), ExecutionStrategy::Worktree);
        assert_eq!(loaded.worktree_dir(), Some("/data/worktrees/repo/chat-one"));

        let moved = service
            .set_chat_working_dir(chat_id, "/repo/other".to_string())
            .await
            .unwrap_or_else(|e| panic!("set_chat_working_dir failed: {e}"));
        assert_eq!(
            moved.execution_strategy(),
            ExecutionStrategy::Worktree,
            "set_chat_working_dir preserves strategy"
        );
        assert_eq!(moved.worktree_dir(), Some("/data/worktrees/repo/chat-one"));

        let renamed = service
            .rename_chat(chat_id, "renamed".to_string())
            .await
            .unwrap_or_else(|e| panic!("rename failed: {e}"));
        assert_eq!(renamed.execution_strategy(), ExecutionStrategy::Worktree);
        assert_eq!(
            renamed.worktree_dir(),
            Some("/data/worktrees/repo/chat-one")
        );

        let back_local = service
            .set_chat_worktree_binding(
                chat_id,
                ExecutionStrategy::Local,
                renamed.worktree_dir().map(str::to_string),
            )
            .await
            .unwrap_or_else(|e| panic!("switch back Local failed: {e}"));
        assert_eq!(back_local.execution_strategy(), ExecutionStrategy::Local);
        assert_eq!(
            back_local.worktree_dir(),
            Some("/data/worktrees/repo/chat-one"),
            "worktree path kept for reference after switching to Local"
        );
        assert_eq!(back_local.working_dir(), Some("/repo/other"));
    }
    {
        let storage = open_disk_retry(&dir).await;
        let loaded = storage
            .chats()
            .get_chat(chat_id)
            .await
            .unwrap_or_else(|e| panic!("get chat after second reopen failed: {e}"));
        assert_eq!(loaded.execution_strategy(), ExecutionStrategy::Local);
        assert_eq!(loaded.worktree_dir(), Some("/data/worktrees/repo/chat-one"));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
