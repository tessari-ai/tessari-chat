//! `SH3` persistence and reopen tests for per-chat remote SSH working location.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tessari_chat_types::{ChatId, RemoteTarget};

use super::ChatEntity;
use crate::Storage;
use tessari_chat_core::chats::ExecutionStrategy;

static NEXT_TMP: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "tessari-sh3-store-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn open_disk_retry(dir: &Path) -> Storage {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut tick = tokio::time::interval(Duration::from_millis(20));
    loop {
        tick.tick().await;
        match Storage::open_tessarikv(dir).await {
            Ok(s) => return s,
            Err(e) => {
                assert!(e.to_string().contains("locked"), "non-lock open error: {e}");
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "locked store reopen timeout"
                );
            }
        }
    }
}

#[test]
fn sh3_remote_target_entity_serde_legacy_default_and_validation() {
    let legacy = r#"{"id":"550e8400-e29b-41d4-a716-446655440001","title":"legacy","created_at_millis":1,"updated_at_millis":2}"#;
    let entity: ChatEntity =
        serde_json::from_str(legacy).unwrap_or_else(|e| panic!("legacy chat row must decode: {e}"));
    assert_eq!(entity.remote_target, None);
    assert_eq!(entity.execution_strategy, "local");

    let rt = RemoteTarget::new("host-1", "/srv/app")
        .unwrap_or_else(|e| panic!("valid target failed: {e}"));
    let with_remote = ChatEntity {
        id: entity.id.clone(),
        title: entity.title.clone(),
        created_at_millis: 1,
        updated_at_millis: 2,
        project_id: None,
        working_dir: None,
        execution_strategy: ExecutionStrategy::Local.as_str().to_string(),
        chat_mode: "chat".to_string(),
        worktree_dir: None,
        remote_target: Some(rt.clone()),
    };
    let json = serde_json::to_string(&with_remote).unwrap_or_default();
    assert!(json.contains("\"remote_target\""));
    assert!(!json.contains("\"execution_strategy\""));
    let back: ChatEntity = serde_json::from_str(&json).unwrap_or_else(|e| panic!("decode: {e}"));
    assert_eq!(back.remote_target, Some(rt));

    let local = ChatEntity {
        remote_target: None,
        ..with_remote
    };
    let local_json = serde_json::to_string(&local).unwrap_or_default();
    assert!(
        !local_json.contains("\"remote_target\""),
        "local None target stays omitted from row json: {local_json}"
    );

    assert!(RemoteTarget::new("host-1", "~/app").is_err());
    assert!(RemoteTarget::new("host-1", "relative/dir").is_err());
    assert!(RemoteTarget::new("host-1", "/a/../b").is_err());
    assert!(RemoteTarget::new("host-1", "/srv/\napp").is_err());
}

#[tokio::test]
async fn sh3_remote_target_tessarikv_reopen_roundtrip_and_clear() {
    let tmp = TempDir::new("reopen");
    let dir = tmp.0.join("db");
    let cid;
    {
        let storage = Storage::open_tessarikv(&dir)
            .await
            .unwrap_or_else(|e| panic!("open1: {e}"));
        let chat = storage
            .chats()
            .create_chat(Some("remote-chat".to_string()), None)
            .await
            .unwrap_or_else(|e| panic!("create: {e}"));
        cid = chat.id();
        assert!(chat.remote_target().is_none(), "new chat defaults to local");

        let bad = RemoteTarget {
            host_id: "host-1".to_string(),
            remote_dir: "~/escape".to_string(),
        };
        assert!(
            storage
                .chats()
                .set_chat_remote_target(cid, Some(bad))
                .await
                .is_err(),
            "service must reject non-absolute remote_dir even via struct literal"
        );

        let rt = RemoteTarget::new("host-abc", "/srv/app").unwrap_or_else(|e| panic!("rt: {e}"));
        let updated = storage
            .chats()
            .set_chat_remote_target(cid, Some(rt))
            .await
            .unwrap_or_else(|e| panic!("set remote: {e}"));
        assert_eq!(
            updated.remote_target().map(|t| t.remote_dir.as_str()),
            Some("/srv/app")
        );
    }
    {
        let storage = open_disk_retry(&dir).await;
        let loaded = storage
            .chats()
            .get_chat(cid)
            .await
            .unwrap_or_else(|e| panic!("get after reopen: {e}"));
        let rt = loaded
            .remote_target()
            .unwrap_or_else(|| panic!("target missing"));
        assert_eq!(rt.host_id, "host-abc");
        assert_eq!(rt.remote_dir, "/srv/app");

        let cleared = storage
            .chats()
            .set_chat_remote_target(cid, None)
            .await
            .unwrap_or_else(|e| panic!("clear remote: {e}"));
        assert!(cleared.remote_target().is_none());
    }
    let _: ChatId = cid;
}
