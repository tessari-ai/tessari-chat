use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use tessari_chat_storage::Storage;

use super::{
    app_settings_fallback_warning, database_unavailable_message, open_durable_storage_or_log,
    DbOpenFailure,
};

pub(super) fn temp_dir(tag: &str) -> std::path::PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let p = std::env::temp_dir().join(format!(
        "tessari-startdb-{tag}-{}-{nonce}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp dir");
    p
}

#[test]
fn unavailable_message_and_settings_warning_distinguish_missing_key_from_error() {
    let msg = database_unavailable_message(Path::new("/tmp/example-db"), "lock held by process");
    assert!(
        msg.contains("Database unavailable at")
            && msg.contains("/tmp/example-db")
            && msg.contains("lock held by process"),
        "message names unavailable DB path and cause, got: {msg}"
    );

    let missing: tessari_chat_storage::Result<Option<tessari_chat_ui::AppSettings>> = Ok(None);
    assert_eq!(
        app_settings_fallback_warning(&missing),
        None,
        "absent settings row is normal first run, no warning"
    );
    let err: tessari_chat_storage::Result<Option<tessari_chat_ui::AppSettings>> = Err(
        tessari_chat_storage::Error::Decode("corrupt json".to_string()),
    );
    let warn = app_settings_fallback_warning(&err).expect("Err produces warning text");
    assert!(
        warn.contains("corrupt json"),
        "warning includes underlying decode error: {warn}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failing_durable_open_writes_0600_log_and_returns_error_without_ram_fallback() {
    let base = temp_dir("fail-open");
    let db_dir = base.join("db");
    let log_dir = base.join("logs");
    std::fs::create_dir_all(&log_dir).unwrap();
    let log_path = log_dir.join("startup-errors.log");
    std::fs::write(&log_path, b"earlier line\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&log_path, std::fs::Permissions::from_mode(0o644)).unwrap();
    }

    let failure: Result<Storage, DbOpenFailure> =
        open_durable_storage_or_log(&db_dir, &log_path, || async {
            Err(tessari_chat_storage::Error::Engine(
                "simulated lock failure on open".to_string(),
            ))
        })
        .await;

    let failure = match failure {
        Ok(_) => panic!("failing opener must never yield a Storage (no in-memory fallback)"),
        Err(f) => f,
    };
    assert_eq!(failure.db_dir, db_dir);
    assert!(
        failure.message.contains("simulated lock failure on open"),
        "typed error carries cause: {}",
        failure.message
    );
    assert!(
        database_unavailable_message(&failure.db_dir, &failure.message)
            .contains("simulated lock failure on open")
    );

    assert!(
        log_path.exists(),
        "startup-errors.log must exist after failed open"
    );
    let content = std::fs::read_to_string(&log_path).expect("read startup log");
    assert!(
        content.contains("earlier line"),
        "append-only log preserves prior lines"
    );
    assert!(
        content.contains("simulated lock failure on open")
            && content.contains(db_dir.to_string_lossy().as_ref())
    );
    for line in content.lines() {
        assert!(!line.trim().is_empty(), "no blank log lines");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&log_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "startup-errors.log tightened to owner-only 0600 even from pre-existing 0644"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failing_open_with_multiline_error_keeps_one_log_line_per_entry() {
    let base = temp_dir("multiline");
    let log_path = base.join("logs").join("startup-errors.log");
    let res = open_durable_storage_or_log(&base.join("db"), &log_path, || async {
        Err(tessari_chat_storage::Error::Engine(
            "line one\nline two".to_string(),
        ))
    })
    .await;
    assert!(res.is_err());
    let content = std::fs::read_to_string(&log_path).expect("log written on fresh path");
    assert_eq!(
        content.lines().count(),
        1,
        "multiline error sanitized to single log entry: {content:?}"
    );
    assert!(content.contains("line one") && content.contains("line two"));
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn successful_durable_open_returns_real_durable_storage_without_error_log() {
    let base = temp_dir("ok-open");
    let db_dir = base.join("db");
    let log_path = base.join("logs").join("startup-errors.log");
    let dir_for_open = db_dir.clone();
    let opened = open_durable_storage_or_log(&db_dir, &log_path, move || async move {
        Storage::open_tessarikv(&dir_for_open).await
    })
    .await;
    let storage = match opened {
        Ok(s) => s,
        Err(e) => panic!("expected durable open Ok, got {e}"),
    };
    storage
        .settings()
        .set("w7_durable", &"durable-val".to_string())
        .await
        .expect("set");
    assert!(
        !log_path.exists(),
        "no error log written on successful open"
    );

    // Drop and reopen after background lock release to prove durable on-disk storage (not RAM).
    drop(storage);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let reopened = loop {
        match Storage::open_tessarikv(&db_dir).await {
            Ok(s) => break s,
            Err(_) => {
                assert!(tokio::time::Instant::now() < deadline, "reopen timeout");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    };
    assert_eq!(
        reopened
            .settings()
            .get::<String>("w7_durable")
            .await
            .unwrap_or(None)
            .as_deref(),
        Some("durable-val"),
        "value read back from durable disk DB"
    );
    drop(reopened);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn load_app_settings_on_corrupt_row_returns_defaults_with_warning_signal() {
    let base = temp_dir("corrupt-settings");
    let storage = Storage::in_memory().await.expect("in_memory");
    storage
        .settings()
        .set("app_settings", &42u32)
        .await
        .expect("store non-object json");
    let engine = Arc::new(tessari_chat_infrastructure::engines::EchoEngine::new(
        "echo".to_string(),
    ));
    let store =
        crate::stream_error_survival_tests::build_store_with_engine(&base, &storage, engine);
    let loaded = store.load_app_settings_impl().await;
    assert_eq!(
        loaded.system_prompt,
        tessari_chat_ui::AppSettings::default().system_prompt
    );
    let raw = storage
        .settings()
        .get::<tessari_chat_ui::AppSettings>("app_settings")
        .await;
    let warn = app_settings_fallback_warning(&raw);
    assert!(
        warn.is_some(),
        "corrupt settings decode produces warning instead of silent .ok()"
    );

    let missing_store = store.load_app_settings_impl().await;
    let _ = missing_store;
    let _ = std::fs::remove_dir_all(&base);
}
