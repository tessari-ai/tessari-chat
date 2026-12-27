//! Per-chat `Chat`/`Coding` mode domain + TessariKV persistence tests.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use tessari_chat_core::chats::{ChatMode, ExecutionStrategy};
use tessari_chat_types::ChatId;

use super::ChatEntity;
use crate::Storage;

static NEXT_TMP: AtomicU64 = AtomicU64::new(1);

fn tmp_dir(tag: &str) -> PathBuf {
    let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "tessari-chatmode-{tag}-{}-{seq}",
        std::process::id()
    ))
}

async fn open_disk_retry(dir: &std::path::Path) -> Storage {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut tick = tokio::time::interval(Duration::from_millis(20));
    loop {
        tick.tick().await;
        match Storage::open_tessarikv(dir).await {
            Ok(s) => return s,
            Err(e) => {
                assert!(
                    e.to_string().contains("locked"),
                    "non-lock reopen failure: {e}"
                );
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "timed out reopening store"
                );
            }
        }
    }
}

#[test]
fn chat_mode_legacy_entity_and_unknown_token_default_to_chat() {
    let legacy = r#"{"id":"550e8400-e29b-41d4-a716-446655440001","title":"legacy","created_at_millis":1,"updated_at_millis":2}"#;
    let entity: ChatEntity =
        serde_json::from_str(legacy).expect("legacy row decodes without chat_mode");
    assert_eq!(entity.chat_mode, "chat");
    assert_eq!(ChatMode::from_token(&entity.chat_mode), ChatMode::Chat);
    assert_eq!(ChatMode::from_token("bogus"), ChatMode::Chat);

    let chat = tessari_chat_core::chats::Chat::new(ChatId::new(), SystemTime::now());
    assert_eq!(chat.chat_mode(), ChatMode::Chat);
    assert!(!chat.chat_mode().hooks_enabled());
}

#[test]
fn chat_mode_default_entity_omits_key_and_coding_keeps_it() {
    let default_entity = ChatEntity {
        id: "550e8400-e29b-41d4-a716-446655440001".to_string(),
        title: "t".to_string(),
        created_at_millis: 1,
        updated_at_millis: 1,
        project_id: None,
        working_dir: None,
        execution_strategy: "local".to_string(),
        worktree_dir: None,
        remote_target: None,
        chat_mode: ChatMode::Chat.as_str().to_string(),
    };
    let json = serde_json::to_string(&default_entity).expect("serialize default");
    assert!(
        !json.contains("\"chat_mode\""),
        "default chat mode omitted: {json}"
    );

    let coding = ChatEntity {
        chat_mode: ChatMode::Coding.as_str().to_string(),
        ..default_entity
    };
    let coding_json = serde_json::to_string(&coding).expect("serialize coding");
    assert!(
        coding_json.contains("\"chat_mode\":\"coding\""),
        "coding mode serialized: {coding_json}"
    );
}

#[tokio::test]
async fn set_chat_mode_persists_across_real_tessarikv_reopen_and_preserves_other_settings() {
    let dir = tmp_dir("reopen");
    let _ = std::fs::remove_dir_all(&dir);
    let chat_id;
    {
        let storage = Storage::open_tessarikv(&dir)
            .await
            .expect("open tessarikv first");
        let service = storage.chats();
        let chat = service
            .create_chat(Some("chat mode persist".to_string()), None)
            .await
            .expect("create chat");
        chat_id = chat.id();
        assert_eq!(chat.chat_mode(), ChatMode::Chat);

        service
            .set_chat_working_dir(chat_id, "/tmp/cm-work".to_string())
            .await
            .expect("set working dir");
        service
            .set_chat_worktree_binding(chat_id, ExecutionStrategy::Local, None)
            .await
            .expect("set strategy");

        let saved = service
            .set_chat_mode(chat_id, ChatMode::Coding)
            .await
            .expect("set chat mode Coding");
        assert_eq!(saved.chat_mode(), ChatMode::Coding);
        assert_eq!(saved.working_dir(), Some("/tmp/cm-work"));
    }
    {
        let storage = open_disk_retry(&dir).await;
        let service = storage.chats();
        let loaded = service
            .get_chat(chat_id)
            .await
            .expect("reload after reopen");
        assert_eq!(
            loaded.chat_mode(),
            ChatMode::Coding,
            "Coding survives reopen"
        );

        // Unrelated chat mutations must never reset the stored chat mode.
        service
            .rename_chat(chat_id, "renamed".to_string())
            .await
            .expect("rename");
        service
            .set_chat_working_dir(chat_id, "/tmp/cm-work-2".to_string())
            .await
            .expect("change working dir");
        service
            .append_message(
                chat_id,
                tessari_chat_core::chats::Role::User,
                "hi",
                Vec::new(),
            )
            .await
            .expect("append message");
        let after = service
            .get_chat(chat_id)
            .await
            .expect("get after mutations");
        assert_eq!(
            after.chat_mode(),
            ChatMode::Coding,
            "mutations preserve Coding mode"
        );

        service
            .set_chat_mode(chat_id, ChatMode::Chat)
            .await
            .expect("switch back to Chat");
        let back = service
            .get_chat(chat_id)
            .await
            .expect("get after back switch");
        assert_eq!(back.chat_mode(), ChatMode::Chat);
        assert!(!back.chat_mode().hooks_enabled());
    }
    let _ = std::fs::remove_dir_all(&dir);
}
