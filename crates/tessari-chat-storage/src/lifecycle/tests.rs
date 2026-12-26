use std::time::Duration;

use super::{bounded_close_future, DbCloseHandle};
use crate::Storage;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let p = std::env::temp_dir().join(format!(
        "tessari-dblife-{tag}-{}-{nonce}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn file_names(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("read db dir")
        .map(|e| {
            e.expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

#[tokio::test]
async fn bounded_close_future_times_out_pending_and_passes_ready_control() {
    let control = bounded_close_future(Duration::from_secs(2), async { Ok(()) }).await;
    assert_eq!(
        control,
        Ok(()),
        "ready close future returns Ok inside budget"
    );

    let timed = tokio::time::timeout(
        Duration::from_secs(5),
        bounded_close_future(Duration::from_millis(20), std::future::pending()),
    )
    .await
    .expect("outer guard must never fire");
    let msg = timed.expect_err("pending close future must time out");
    assert!(
        msg.contains("timed out"),
        "timeout error names timeout, got: {msg}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn storage_close_handle_closes_db_and_immediately_reopens_without_data_loss() {
    let base = temp_dir("clean-close");
    let db_dir = base.join("db");
    let files_before;
    {
        let storage = Storage::open_tessarikv(&db_dir)
            .await
            .expect("open storage");
        storage
            .settings()
            .set("w7_k1", &"val-one".to_string())
            .await
            .expect("set k1");
        storage
            .settings()
            .set("w7_k2", &42u64)
            .await
            .expect("set k2");
        storage
            .chats()
            .create_chat(Some("persisted-chat".to_string()), None)
            .await
            .expect("chat");
        files_before = file_names(&db_dir);
        let handle: DbCloseHandle = storage.close_handle();
        drop(storage);

        let res = tokio::time::timeout(
            Duration::from_secs(5),
            handle.close_with_budget(Duration::from_secs(2)),
        )
        .await;
        let inner = match res {
            Ok(r) => r,
            Err(_) => panic!("close_with_budget hung past outer timeout"),
        };
        assert!(inner.is_ok(), "clean close must succeed Ok, got {inner:?}");
    }

    let files_after = file_names(&db_dir);
    assert_eq!(
        files_after, files_before,
        "measured tessarikv 0.2.0 clean close leaves identical file-name set (no temp debris, .log kept)"
    );
    assert!(
        files_after.iter().any(|f| f == "LOCK"),
        "LOCK file in set: {files_after:?}"
    );

    // Clean close awaited log task and released StorageLock: immediate reopen with NO retry loop.
    let reopened = Storage::open_tessarikv(&db_dir)
        .await
        .expect("immediate reopen on first try after clean close");
    assert_eq!(
        reopened
            .settings()
            .get::<String>("w7_k1")
            .await
            .expect("get k1")
            .as_deref(),
        Some("val-one")
    );
    assert_eq!(
        reopened
            .settings()
            .get::<u64>("w7_k2")
            .await
            .expect("get k2"),
        Some(42)
    );
    let chats = reopened.chats().list_chats().await.expect("list chats");
    assert!(
        chats.iter().any(|c| c.title() == "persisted-chat"),
        "written chat survived close/reopen"
    );
    let h2 = reopened.close_handle();
    drop(reopened);
    let _ = h2.close_with_budget(Duration::from_secs(2)).await;
    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn storage_close_handle_fails_bounded_when_service_still_held_and_preserves_data() {
    let base = temp_dir("held-close");
    let db_dir = base.join("db");
    {
        let storage = Storage::open_tessarikv(&db_dir)
            .await
            .expect("open storage");
        storage
            .settings()
            .set("held_key", &"held-val".to_string())
            .await
            .expect("set");
        let handle = storage.close_handle();
        let held_chats = storage.chats();
        drop(storage);

        let res = tokio::time::timeout(
            Duration::from_secs(3),
            handle.close_with_budget(Duration::from_millis(40)),
        )
        .await;
        let inner = match res {
            Ok(r) => r,
            Err(_) => panic!("close_with_budget hung past outer timeout"),
        };
        let err = match inner {
            Ok(()) => panic!("expected bounded refusal while service Arc<Db> still held"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("strong_count=") && err.contains("budget"),
            "refusal names strong_count and budget, got: {err}"
        );

        let still_ok = held_chats
            .create_chat(Some("still-works".to_string()), None)
            .await;
        assert!(
            still_ok.is_ok(),
            "timed-out close must not break still-held live services"
        );
        drop(held_chats);
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[tokio::test]
async fn post_open_permission_hardening_ignores_vanished_entry_between_readdir_and_chmod() {
    use std::os::unix::fs::PermissionsExt;
    let base = temp_dir("perm-race");
    std::fs::write(base.join("victim.sst"), b"v").unwrap();
    std::fs::write(base.join("keep.sst"), b"k").unwrap();
    std::fs::set_permissions(
        base.join("victim.sst"),
        std::fs::Permissions::from_mode(0o644),
    )
    .unwrap();
    std::fs::set_permissions(
        base.join("keep.sst"),
        std::fs::Permissions::from_mode(0o644),
    )
    .unwrap();

    let report = crate::storage::harden_db_permissions_with(
        &base,
        |p| {
            if p.file_name().map(|n| n == "victim.sst").unwrap_or(false) {
                let _ = std::fs::remove_file(p);
            }
        },
        |p, m| std::fs::set_permissions(p, m),
    )
    .expect("post-open permission hardening must not fail on NotFound race");

    assert_eq!(
        report.skipped_missing, 1,
        "one vanished entry counted as skipped_missing"
    );
    assert_eq!(report.warnings, 0, "NotFound race is not a warning");
    let mode = std::fs::metadata(base.join("keep.sst"))
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "remaining file still hardened to 0600");
    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[tokio::test]
async fn post_open_permission_hardening_counts_non_notfound_errors_without_failing() {
    use std::os::unix::fs::PermissionsExt;
    let base = temp_dir("perm-denied");
    std::fs::write(base.join("denied.log"), b"d").unwrap();
    std::fs::write(base.join("ok.sst"), b"k").unwrap();

    let report = crate::storage::harden_db_permissions_with(
        &base,
        |_| {},
        |p, m| {
            if p.file_name().map(|n| n == "denied.log").unwrap_or(false) {
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "simulated chmod EPERM",
                ))
            } else {
                std::fs::set_permissions(p, m)
            }
        },
    )
    .expect("non-NotFound entry chmod error must not fail already-open DB");

    assert_eq!(
        report.warnings, 1,
        "one non-NotFound chmod error counted in warnings"
    );
    assert!(
        report.hardened >= 1,
        "other entries still hardened: {report:?}"
    );
    let mode = std::fs::metadata(base.join("ok.sst"))
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);
    let _ = std::fs::remove_dir_all(&base);
}
