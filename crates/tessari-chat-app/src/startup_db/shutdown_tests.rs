//! Tests for `shutdown_store_and_close_db` budgeted store release and DB close.

use std::sync::Arc;
use std::time::Duration;

use tessari_chat_storage::Storage;

use super::tests::temp_dir;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_store_and_close_db_releases_store_and_closes_db_for_immediate_reopen() {
    let base = temp_dir("graceful-close");
    let db_dir = base.join("db");
    let storage = Storage::open_tessarikv(&db_dir)
        .await
        .expect("open durable storage");
    storage
        .settings()
        .set("w7_quit_k", &"saved-before-quit".to_string())
        .await
        .expect("set");
    let close_handle = storage.close_handle();
    let engine = Arc::new(tessari_chat_infrastructure::engines::EchoEngine::new(
        "echo".to_string(),
    ));
    let store = Arc::new(crate::stream_error_survival_tests::build_store_with_engine(
        &base, &storage, engine,
    ));
    drop(storage); // drop aggregate services; StorageStore holds service handles

    let res = tokio::time::timeout(
        Duration::from_secs(5),
        super::shutdown_store_and_close_db(
            move || Some(store),
            close_handle,
            Duration::from_millis(1500),
        ),
    )
    .await
    .expect("graceful shutdown returns within outer guard");
    assert!(
        res.is_ok(),
        "expected clean store+db shutdown Ok, got {res:?}"
    );

    let reopened = Storage::open_tessarikv(&db_dir)
        .await
        .expect("immediate reopen after graceful shutdown without retry");
    assert_eq!(
        reopened
            .settings()
            .get::<String>("w7_quit_k")
            .await
            .unwrap_or(None)
            .as_deref(),
        Some("saved-before-quit")
    );
    let h = reopened.close_handle();
    drop(reopened);
    let _ = h.close_with_budget(Duration::from_secs(2)).await;
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_store_and_close_db_refuses_bounded_when_other_store_refs_survive() {
    let base = temp_dir("held-store-close");
    let db_dir = base.join("db");
    let storage = Storage::open_tessarikv(&db_dir)
        .await
        .expect("open durable storage");
    let close_handle = storage.close_handle();
    let engine = Arc::new(tessari_chat_infrastructure::engines::EchoEngine::new(
        "echo".to_string(),
    ));
    let store = Arc::new(crate::stream_error_survival_tests::build_store_with_engine(
        &base, &storage, engine,
    ));
    let survivor = store.clone();
    drop(storage);

    let res = tokio::time::timeout(
        Duration::from_secs(5),
        super::shutdown_store_and_close_db(
            move || Some(store),
            close_handle,
            Duration::from_millis(60),
        ),
    )
    .await
    .expect("returns within outer guard");
    let msg = match res {
        Ok(()) => panic!("must not report clean Db close while survivor StorageStore still alive"),
        Err(m) => m,
    };
    assert!(
        msg.contains("strong_count"),
        "names remaining strong count, got: {msg}"
    );
    assert!(
        survivor.load_app_settings_impl().await.system_prompt
            == tessari_chat_ui::AppSettings::default().system_prompt
    );
    drop(survivor);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let _ = std::fs::remove_dir_all(&base);
}
