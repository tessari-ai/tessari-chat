//! Project default folder persistence, inheritance and isolation tests.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tessari_chat_types::ProjectId;

use super::ProjectEntity;
use crate::Storage;

static SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("tessari-pdir-{tag}-{}-{seq}", std::process::id()));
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
                    "locked reopen timeout"
                );
            }
        }
    }
}

#[test]
fn project_entity_legacy_json_without_default_dir_decodes_none() {
    let legacy = r#"{"id":"550e8400-e29b-41d4-a716-446655440001","name":"Legacy","created_at_millis":1,"updated_at_millis":2}"#;
    let entity: ProjectEntity =
        serde_json::from_str(legacy).unwrap_or_else(|e| panic!("decode: {e}"));
    assert_eq!(entity.default_working_dir, None);
}

#[tokio::test]
async fn project_default_dir_inheritance_and_per_chat_override_isolated() {
    let storage = Storage::in_memory()
        .await
        .unwrap_or_else(|e| panic!("in_memory: {e}"));
    let chats = storage.chats();

    let project = chats
        .create_project(Some("Work".to_string()))
        .await
        .unwrap_or_else(|e| panic!("proj: {e}"));
    let pid = project.id();
    assert_eq!(project.default_working_dir(), None);

    let before = chats
        .create_chat(Some("before".to_string()), Some(pid))
        .await
        .unwrap_or_else(|e| panic!("c0: {e}"));
    assert_eq!(
        before.working_dir(),
        None,
        "chat created before default set stays unset"
    );

    let updated = chats
        .set_project_default_dir(pid, Some("/tmp/proj-a".to_string()))
        .await
        .unwrap_or_else(|e| panic!("set default: {e}"));
    assert_eq!(updated.default_working_dir(), Some("/tmp/proj-a"));

    let c1 = chats
        .create_chat(Some("c1".to_string()), Some(pid))
        .await
        .unwrap_or_else(|e| panic!("c1: {e}"));
    assert_eq!(
        c1.working_dir(),
        Some("/tmp/proj-a"),
        "new chat inherits project default"
    );

    let ungrouped = chats
        .create_chat(Some("ung".to_string()), None)
        .await
        .unwrap_or_else(|e| panic!("ung: {e}"));
    assert_eq!(
        ungrouped.working_dir(),
        None,
        "ungrouped chat never inherits project folder"
    );

    chats
        .set_chat_working_dir(c1.id(), "/tmp/chat-override".to_string())
        .await
        .unwrap_or_else(|e| panic!("override: {e}"));
    let projects = chats
        .list_projects()
        .await
        .unwrap_or_else(|e| panic!("list: {e}"));
    let p_after = projects
        .iter()
        .find(|p| p.id() == pid)
        .unwrap_or_else(|| panic!("project listed"));
    assert_eq!(
        p_after.default_working_dir(),
        Some("/tmp/proj-a"),
        "per-chat override never mutates project default"
    );

    let renamed = chats
        .rename_project(pid, "Work renamed".to_string())
        .await
        .unwrap_or_else(|e| panic!("rename: {e}"));
    assert_eq!(
        renamed.default_working_dir(),
        Some("/tmp/proj-a"),
        "project rename preserves default folder"
    );

    let c2 = chats
        .create_chat(Some("c2".to_string()), Some(pid))
        .await
        .unwrap_or_else(|e| panic!("c2: {e}"));
    assert_eq!(c2.working_dir(), Some("/tmp/proj-a"));
    assert_eq!(before.working_dir(), None);
    assert_eq!(
        chats.get_chat(c1.id()).await.unwrap().working_dir(),
        Some("/tmp/chat-override")
    );

    let changed = chats
        .set_project_default_dir(pid, Some("   ".to_string()))
        .await
        .unwrap_or_else(|e| panic!("ws clear: {e}"));
    assert_eq!(
        changed.default_working_dir(),
        None,
        "whitespace default normalizes to None"
    );
    let after_clear = chats
        .create_chat(Some("after-clear".to_string()), Some(pid))
        .await
        .unwrap_or_else(|e| panic!("ac: {e}"));
    assert_eq!(after_clear.working_dir(), None);

    assert!(
        chats
            .set_project_default_dir(ProjectId::new(), Some("/tmp/x".to_string()))
            .await
            .is_err(),
        "missing project returns error"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn project_default_dir_survives_tessarikv_reopen() {
    let t = TempDir::new("reopen");
    let dir = t.0.join("db");
    let pid: ProjectId;
    {
        let storage = open_disk_retry(&dir).await;
        let p = storage
            .chats()
            .create_project(Some("DiskProj".to_string()))
            .await
            .unwrap_or_else(|e| panic!("create proj: {e}"));
        pid = p.id();
        storage
            .chats()
            .set_project_default_dir(pid, Some("/tmp/disk-default".to_string()))
            .await
            .unwrap_or_else(|e| panic!("set disk default: {e}"));
    }
    {
        let storage = open_disk_retry(&dir).await;
        let projects = storage
            .chats()
            .list_projects()
            .await
            .unwrap_or_else(|e| panic!("list: {e}"));
        let found = projects
            .iter()
            .find(|p| p.id() == pid)
            .unwrap_or_else(|| panic!("project missing after reopen"));
        assert_eq!(
            found.default_working_dir(),
            Some("/tmp/disk-default"),
            "project default persists on disk reopen"
        );
        let c = storage
            .chats()
            .create_chat(Some("reopened".to_string()), Some(pid))
            .await
            .unwrap_or_else(|e| panic!("chat: {e}"));
        assert_eq!(c.working_dir(), Some("/tmp/disk-default"));
    }
}
