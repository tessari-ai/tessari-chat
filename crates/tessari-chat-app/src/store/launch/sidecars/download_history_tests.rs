//! Integration tests for DB-backed download history persistence and entry deletion.

use tessari_chat_ui::download_history::{
    remove_history_entry, DownloadHistoryEntry, DownloadHistoryRecord, DownloadHistoryStatus,
    DOWNLOAD_HISTORY_SETTING_KEY,
};
use tessari_chat_ui::views::ChatStore;

use super::pack_pending_tests::{build_store, open_disk_with_retry, temp_dir};

fn entry(id: &str) -> DownloadHistoryEntry {
    DownloadHistoryEntry {
        id: id.to_string(),
        key: format!("pack/dest/{id}"),
        title: format!("Pack {id}"),
        engine: "qwen4_fast".to_string(),
        source: "chenwainuo/Qwen4-35B-A3B-qwen4_fast".to_string(),
        dest_path: "/tmp/models/qwen4-fast".to_string(),
        status: DownloadHistoryStatus::Completed,
        downloaded_bytes: 27_006_385_534,
        total_bytes: 27_006_385_534,
        started_at_ms: 1_735_689_600_000,
        finished_at_ms: 1_735_689_700_000,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_save_and_load_download_history_across_store_instances() {
    let base = temp_dir("hist-inst");
    let storage = tessari_chat_storage::Storage::in_memory()
        .await
        .expect("in_memory");
    let store1 = build_store(&storage, &base);
    let store2 = build_store(&storage, &base);
    let items = vec![entry("a"), entry("b")];
    store1
        .save_download_history(items.clone(), 1)
        .await
        .expect("save history rev 1");
    assert_eq!(store2.load_download_history().await, items);
    let _ = tokio::fs::remove_dir_all(&base).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_save_download_history_stale_revision_cannot_overwrite_newer() {
    let base = temp_dir("hist-rev");
    let storage = tessari_chat_storage::Storage::in_memory()
        .await
        .expect("in_memory");
    let store = build_store(&storage, &base);
    store
        .save_download_history(vec![entry("new")], 5)
        .await
        .expect("save rev 5");
    store
        .save_download_history(vec![entry("old")], 2)
        .await
        .expect("stale rev 2");
    assert_eq!(store.load_download_history().await, vec![entry("new")]);
    let _ = tokio::fs::remove_dir_all(&base).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_load_download_history_corrupt_or_unknown_version_returns_empty() {
    let base = temp_dir("hist-corrupt");
    let storage = tessari_chat_storage::Storage::in_memory()
        .await
        .expect("in_memory");
    let store = build_store(&storage, &base);
    storage
        .settings()
        .set(DOWNLOAD_HISTORY_SETTING_KEY, &12345_u64)
        .await
        .expect("raw int");
    assert!(store.load_download_history().await.is_empty());

    let wrong_ver = DownloadHistoryRecord {
        version: 99,
        revision: 1,
        entries: vec![entry("x")],
    };
    storage
        .settings()
        .set(DOWNLOAD_HISTORY_SETTING_KEY, &wrong_ver)
        .await
        .expect("wrong version");
    assert!(store.load_download_history().await.is_empty());
    let _ = tokio::fs::remove_dir_all(&base).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_disk_db_reopen_preserves_history_and_per_entry_deletion() {
    let base = temp_dir("hist-disk");
    let db_dir = base.join("db");
    tokio::fs::create_dir_all(&db_dir).await.expect("mkdir db");

    let st1 = open_disk_with_retry(&db_dir).await;
    {
        let s1 = build_store(&st1, &base);
        s1.save_download_history(vec![entry("1"), entry("2"), entry("3")], 10)
            .await
            .expect("save 3 before close");
    }
    drop(st1);

    let st2 = open_disk_with_retry(&db_dir).await;
    {
        let s2 = build_store(&st2, &base);
        let loaded = s2.load_download_history().await;
        assert_eq!(loaded.len(), 3, "history survives real DB close and reopen");
        let after_remove = remove_history_entry(&loaded, "2");
        assert_eq!(after_remove.len(), 2);
        s2.save_download_history(after_remove, 11)
            .await
            .expect("persist deletion");
    }
    drop(st2);

    let st3 = open_disk_with_retry(&db_dir).await;
    {
        let s3 = build_store(&st3, &base);
        let final_list = s3.load_download_history().await;
        assert_eq!(
            final_list.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(),
            vec!["1", "3"],
            "deleted entry stays deleted after second reopen, others intact"
        );
    }
    drop(st3);
    let _ = tokio::fs::remove_dir_all(&base).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_models_root_display_reflects_effective_models_dir_override() {
    let base = temp_dir("hist-root");
    let custom = base.join("my-custom-models");
    let storage = tessari_chat_storage::Storage::in_memory()
        .await
        .expect("in_memory");
    let store = build_store(&storage, &base);
    let mut settings = store.load_app_settings().await;
    settings.models_dir = custom.to_string_lossy().into_owned();
    store
        .save_app_settings(&settings)
        .await
        .expect("save models_dir");
    assert_eq!(
        store.models_root_display().await,
        custom.to_string_lossy().into_owned(),
        "models_root_display returns effective override folder path"
    );
    let _ = tokio::fs::remove_dir_all(&base).await;
}
