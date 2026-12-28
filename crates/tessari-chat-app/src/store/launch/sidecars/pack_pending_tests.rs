//! Integration tests for pending pack persistence and file completion precheck.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use futures::stream::{self, BoxStream};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::EngineId;
use tessari_chat_ui::model_packs::pending::{PendingPacksRecord, PENDING_PACKS_SETTING_KEY};
use tessari_chat_ui::model_packs::{basalt_packs, qwen4_fast_packs};
use tessari_chat_ui::views::ChatStore;

use crate::store::{StorageServices, StorageStore};

struct NoopEngine;

impl Engine for NoopEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        Box::pin(stream::iter(vec![Ok(EngineEvent::Done)]))
    }
    fn context_window(&self) -> Option<u64> {
        Some(4096)
    }
}

pub(crate) fn temp_dir(tag: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(1);
    let n = N.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "tessari-pack-pending-{tag}-{}-{n}",
        std::process::id()
    ))
}

pub(crate) fn build_store(storage: &Storage, base: &Path) -> StorageStore {
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    StorageStore::new(
        services,
        base.join("engines"),
        vec![("installed", base.join("skills"))],
        Arc::new(NoopEngine),
        EngineId::new("fake"),
        "fake".to_string(),
        tessari_chat_infrastructure::models_discovery::ModelDiscovery::default(),
    )
}

pub(crate) async fn open_disk_with_retry(dir: &Path) -> Storage {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(6);
    let mut tick = tokio::time::interval(std::time::Duration::from_millis(20));
    loop {
        tick.tick().await;
        match Storage::open_tessarikv(dir).await {
            Ok(s) => return s,
            Err(e) => {
                let locked = e.to_string().contains("locked");
                if !locked || tokio::time::Instant::now() >= deadline {
                    panic!("open disk storage failed (locked={locked}): {e}");
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_save_and_load_pending_pack_ids_across_store_instances() {
    let base = temp_dir("instances");
    let storage = Storage::in_memory().await.expect("in_memory");
    let store1 = build_store(&storage, &base);
    let store2 = build_store(&storage, &base);

    assert!(store2.load_pending_pack_ids().await.is_empty());
    let qid = qwen4_fast_packs()[0].pack_id.clone();
    let bid = basalt_packs()[0].pack_id.clone();
    store1
        .save_pending_pack_ids(vec![qid.clone(), "unknown-id".to_string(), bid.clone()], 1)
        .await
        .expect("save rev 1");

    assert_eq!(
        store2.load_pending_pack_ids().await,
        vec![qid.clone(), bid.clone()]
    );

    store1
        .save_pending_pack_ids(Vec::new(), 2)
        .await
        .expect("save empty rev 2");
    assert!(store2.load_pending_pack_ids().await.is_empty());
    let _ = tokio::fs::remove_dir_all(&base).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_save_pending_pack_ids_stale_revision_cannot_overwrite_newer() {
    let base = temp_dir("revision");
    let storage = Storage::in_memory().await.expect("in_memory");
    let store = build_store(&storage, &base);
    let qid = qwen4_fast_packs()[0].pack_id.clone();
    let bid = basalt_packs()[0].pack_id.clone();

    store
        .save_pending_pack_ids(vec![qid.clone()], 5)
        .await
        .expect("save rev 5");
    store
        .save_pending_pack_ids(vec![bid], 3)
        .await
        .expect("attempt stale rev 3");

    assert_eq!(store.load_pending_pack_ids().await, vec![qid]);
    let _ = tokio::fs::remove_dir_all(&base).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_load_pending_pack_ids_corrupted_or_unknown_version_returns_empty() {
    let base = temp_dir("corrupt");
    let storage = Storage::in_memory().await.expect("in_memory");
    let store = build_store(&storage, &base);
    let qid = qwen4_fast_packs()[0].pack_id.clone();

    storage
        .settings()
        .set(PENDING_PACKS_SETTING_KEY, &"raw-string-not-record")
        .await
        .expect("write raw string json");
    assert!(store.load_pending_pack_ids().await.is_empty());

    let wrong_version = PendingPacksRecord {
        version: 99,
        revision: 1,
        pack_ids: vec![qid],
    };
    storage
        .settings()
        .set(PENDING_PACKS_SETTING_KEY, &wrong_version)
        .await
        .expect("write version 99");
    assert!(store.load_pending_pack_ids().await.is_empty());
    let _ = tokio::fs::remove_dir_all(&base).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_restart_on_disk_storage_reopen_restores_pending_pack_ids() {
    let base = temp_dir("disk-reopen");
    let db_dir = base.join("db");
    tokio::fs::create_dir_all(&db_dir).await.expect("mkdir db");
    let qid = qwen4_fast_packs()[0].pack_id.clone();

    let storage = open_disk_with_retry(&db_dir).await;
    {
        let store = build_store(&storage, &base);
        store
            .save_pending_pack_ids(vec![qid.clone()], 11)
            .await
            .expect("save before close");
    }
    drop(storage);

    let reopened = open_disk_with_retry(&db_dir).await;
    {
        let store2 = build_store(&reopened, &base);
        assert_eq!(store2.load_pending_pack_ids().await, vec![qid]);
    }
    drop(reopened);
    let _ = tokio::fs::remove_dir_all(&base).await;
}

#[tokio::test]
async fn test_download_engine_pack_bridge_refuses_macos_basalt_and_traversal_before_network() {
    use futures::StreamExt as _;
    let base = temp_dir("pack-bridge");
    let storage = Storage::in_memory().await.expect("in_memory");
    let store = build_store(&storage, &base);

    if std::env::consts::OS == "macos" {
        let mut s = store.download_engine_pack(
            "jesdga/Qwen4-35B-A3B-Basalt",
            vec![("Qwen4-35B-A3B-NVFP4.basalt".to_string(), 34_384_266_513)],
            "basalt/Qwen4-35B-A3B-NVFP4".to_string(),
        );
        let first = tokio::time::timeout(std::time::Duration::from_secs(3), s.next())
            .await
            .expect("immediate refusal")
            .expect("one error item");
        assert!(matches!(&first, Err(e) if e.contains("Windows or Linux")));
    }

    // Traversal relative file in plan is rejected before any HF network spawn (total=0 probe never runs).
    let mut s2 = store.download_engine_pack(
        "org/nonexistent-repo-never-fetched",
        vec![("../escape.bin".to_string(), 100)],
        "qwen4-fast/safe-pack".to_string(),
    );
    let got = tokio::time::timeout(std::time::Duration::from_secs(3), s2.next())
        .await
        .expect("immediate unsafe refusal before network")
        .expect("one item");
    assert!(
        got.is_err(),
        "unsafe pack path refused at store/downloader boundary: {got:?}"
    );
    let _ = tokio::fs::remove_dir_all(&base).await;
}
