//! Deterministic unit tests for `LspPool` gates, caps, LRU, TTL and serialization.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::pool_test_support::{
    clean_outcome, item_e0308, pool_with, FakeFactory, FakeReply, Fixture,
};
use super::{gate_allows, CheckStatus, LspPoolConfig};
use crate::lsp::DocumentCheckOutcome;

#[test]
fn pure_gate_rejects_prefix_sibling_and_accepts_contained_file() {
    let root = Path::new("/tmp/proj");
    let file = Path::new("/tmp/proj/src/a.rs");
    let trusted = vec![PathBuf::from("/tmp/proj")];
    assert!(gate_allows(true, false, root, file, &trusted));
    assert!(
        !gate_allows(false, false, root, file, &trusted),
        "enabled=false refused"
    );
    assert!(
        !gate_allows(true, true, root, file, &trusted),
        "remote=true refused"
    );
    assert!(
        !gate_allows(
            true,
            false,
            Path::new("/tmp/proj-evil"),
            Path::new("/tmp/proj-evil/a.rs"),
            &trusted
        ),
        "sibling string prefix /tmp/proj-evil is not trusted root /tmp/proj"
    );
    assert!(
        !gate_allows(true, false, root, Path::new("/tmp/other/a.rs"), &trusted),
        "file outside canonical root refused"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn disabled_and_remote_requests_never_touch_disk_servers_or_pool() {
    let fx = Fixture::new();
    fx.mkdirs(&["proj"]);
    fx.write("proj/a.rs", "fn a() {}\n");
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let pool = pool_with(factory.clone(), LspPoolConfig::default());

    let mut req = fx.req("proj/a.rs", "proj", &["proj"]);
    req.enabled = false;
    let out = pool.check_after_edit(&req).await;
    assert_eq!(out.status, CheckStatus::Skipped);
    assert_eq!(out.notice, None);

    req.enabled = true;
    req.remote = true;
    let out2 = pool.check_after_edit(&req).await;
    assert_eq!(out2.status, CheckStatus::Skipped);
    assert_eq!(
        factory.launches(),
        0,
        "no server spawned for disabled or remote"
    );
    assert_eq!(pool.active_session_count().await, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn untrusted_roots_sibling_prefix_and_outside_files_are_skipped() {
    let fx = Fixture::new();
    fx.mkdirs(&["proj", "proj-evil", "other"]);
    fx.write("proj/src/a.rs", "fn a() {}\n");
    fx.write("proj-evil/src/a.rs", "fn evil() {}\n");
    fx.write("other/outside.rs", "fn outside() {}\n");
    fx.write("proj/notes.txt", "plain text\n");
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let pool = pool_with(factory.clone(), LspPoolConfig::default());

    let untrusted = fx.req("proj/src/a.rs", "proj", &[]);
    assert_eq!(
        pool.check_after_edit(&untrusted).await.status,
        CheckStatus::Skipped
    );

    let sibling = fx.req("proj-evil/src/a.rs", "proj-evil", &["proj"]);
    assert_eq!(
        pool.check_after_edit(&sibling).await.status,
        CheckStatus::Skipped,
        "proj-evil must not match trusted prefix proj"
    );

    let outside = fx.req("other/outside.rs", "proj", &["proj"]);
    assert_eq!(
        pool.check_after_edit(&outside).await.status,
        CheckStatus::Skipped
    );

    let unsupported = fx.req("proj/notes.txt", "proj", &["proj"]);
    assert_eq!(
        pool.check_after_edit(&unsupported).await.status,
        CheckStatus::Skipped
    );
    assert_eq!(factory.launches(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_binary_reports_not_installed_once_per_call_without_launch() {
    let fx = Fixture::new();
    fx.mkdirs(&["pyproj"]);
    fx.write("pyproj/app.py", "def f():\n    return 1\n");
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let pool = pool_with(factory.clone(), LspPoolConfig::default());
    let mut req = fx.req("pyproj/app.py", "pyproj", &["pyproj"]);
    req.overrides.python = fx
        .base
        .join("missing-pyright")
        .to_string_lossy()
        .into_owned();
    assert!(
        req.overrides.python.starts_with('/'),
        "override must be absolute"
    );

    let out = pool.check_after_edit(&req).await;
    assert_eq!(out.status, CheckStatus::NotInstalled);
    assert_eq!(out.item_count, 0);
    let notice = out.notice.expect("not_installed notice present");
    assert!(notice.contains("status=not_installed"), "notice: {notice}");
    assert!(notice.contains("no auto-download"), "notice: {notice}");
    assert_eq!(
        factory.launches(),
        0,
        "not_installed never spawns via factory"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warm_session_reused_per_language_and_ready_items_formatted() {
    let fx = Fixture::new();
    fx.mkdirs(&["proj"]);
    fx.write("proj/a.rs", "fn a() {}\n");
    fx.write("proj/b.rs", "fn b() {}\n");
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let pool = pool_with(factory.clone(), LspPoolConfig::default());
    let req = fx.req("proj/a.rs", "proj", &["proj"]);

    let out1 = pool.check_after_edit(&req).await;
    assert_eq!(out1.status, CheckStatus::Clean);
    assert_eq!(out1.notice, None, "clean edit produces no notice");

    factory.push_reply(FakeReply::Outcome(DocumentCheckOutcome {
        status: CheckStatus::Ready,
        items: vec![item_e0308()],
    }));
    let mut req2 = req.clone();
    req2.file_path = fx.base.join("proj/b.rs");
    let out2 = pool.check_after_edit(&req2).await;
    assert_eq!(out2.status, CheckStatus::Ready);
    assert_eq!(out2.item_count, 1);
    let notice = out2.notice.expect("ready issues produce notice");
    assert!(notice.contains("status=ready"), "notice: {notice}");
    assert!(
        notice.contains("b.rs:1:1"),
        "1-based line/col in notice: {notice}"
    );
    assert!(
        notice.contains("[error]"),
        "non-color severity label: {notice}"
    );
    assert!(
        notice.contains("E0308"),
        "diagnostic code in notice: {notice}"
    );
    assert_eq!(
        factory.launches(),
        1,
        "same root+language reuses warm session"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pending_timeout_and_stale_statuses_are_explicit_in_notice() {
    let fx = Fixture::new();
    fx.mkdirs(&["proj"]);
    fx.write("proj/a.rs", "fn a() {}\n");
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(DocumentCheckOutcome {
        status: CheckStatus::PendingTimeout,
        items: Vec::new(),
    })));
    let pool = pool_with(factory.clone(), LspPoolConfig::default());
    let req = fx.req("proj/a.rs", "proj", &["proj"]);
    let out1 = pool.check_after_edit(&req).await;
    assert_eq!(out1.status, CheckStatus::PendingTimeout);
    let n1 = out1.notice.expect("pending_timeout notice present");
    assert!(
        n1.contains("status=pending_timeout") && n1.contains("not confirmed clean"),
        "{n1}"
    );

    factory.push_reply(FakeReply::Outcome(DocumentCheckOutcome {
        status: CheckStatus::Stale,
        items: vec![item_e0308()],
    }));
    let out2 = pool.check_after_edit(&req).await;
    assert_eq!(out2.status, CheckStatus::Stale);
    let n2 = out2.notice.expect("stale notice present");
    assert!(n2.contains("status=stale"), "stale label explicit: {n2}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn per_root_and_global_caps_evict_lru_and_shutdown_evicted_sessions() {
    let fx = Fixture::new();
    fx.mkdirs(&["r1", "r2", "r3"]);
    for r in ["r1", "r2", "r3"] {
        fx.write(&format!("{r}/a.rs"), "fn a() {}\n");
        fx.write(&format!("{r}/a.ts"), "export const a = 1;\n");
    }
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let cfg = LspPoolConfig {
        max_sessions_per_root: 1,
        max_sessions_total: 2,
        ..LspPoolConfig::default()
    };
    let pool = pool_with(factory.clone(), cfg);

    // r1 Rust session 0; r1 TS evicts session 0 (per-root cap = 1).
    pool.check_after_edit(&fx.req("r1/a.rs", "r1", &["r1", "r2", "r3"]))
        .await;
    assert_eq!(factory.launches(), 1);
    pool.check_after_edit(&fx.req("r1/a.ts", "r1", &["r1", "r2", "r3"]))
        .await;
    assert_eq!(factory.launches(), 2);
    assert_eq!(pool.active_session_count().await, 1);
    assert_eq!(
        factory.session(0).shutdown_calls.load(Ordering::SeqCst),
        1,
        "per-root LRU evicted and shut down"
    );

    // r2 TS -> 2 sessions (session 1 on r1 TS and session 2 on r2 TS).
    pool.check_after_edit(&fx.req("r2/a.ts", "r2", &["r1", "r2", "r3"]))
        .await;
    assert_eq!(pool.active_session_count().await, 2);

    // Touch r1 TS (makes session 1 MRU; session 2 on r2 becomes LRU), then r3 Rust -> evicts session 2.
    pool.check_after_edit(&fx.req("r1/a.ts", "r1", &["r1", "r2", "r3"]))
        .await;
    pool.check_after_edit(&fx.req("r3/a.rs", "r3", &["r1", "r2", "r3"]))
        .await;
    assert_eq!(
        pool.active_session_count().await,
        2,
        "global cap 2 respected"
    );
    assert_eq!(
        factory.session(2).shutdown_calls.load(Ordering::SeqCst),
        1,
        "oldest last_used LRU evicted"
    );
    assert_eq!(
        factory.session(1).shutdown_calls.load(Ordering::SeqCst),
        0,
        "recently used session kept"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_caps_allow_three_families_per_root_and_eight_global() {
    let fx = Fixture::new();
    for i in 0..4 {
        fx.mkdirs(&[&format!("root{i}")]);
        fx.write(&format!("root{i}/a.rs"), "fn a() {}\n");
        fx.write(&format!("root{i}/a.ts"), "const a = 1;\n");
        fx.write(&format!("root{i}/a.py"), "a = 1\n");
    }
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let pool = pool_with(factory.clone(), LspPoolConfig::default());
    for r in 0..3 {
        let dir = format!("root{r}");
        let t = fx.req(&format!("{dir}/a.rs"), &dir, &[dir.as_str()]);
        pool.check_after_edit(&t).await;
        pool.check_after_edit(&fx.req(&format!("{dir}/a.ts"), &dir, &[dir.as_str()]))
            .await;
        pool.check_after_edit(&fx.req(&format!("{dir}/a.py"), &dir, &[dir.as_str()]))
            .await;
    }
    assert_eq!(
        pool.active_session_count().await,
        8,
        "default global cap is 8, 3 roots * 3 langs -> 8"
    );

    pool.check_after_edit(&fx.req("root3/a.rs", "root3", &["root3"]))
        .await;
    assert_eq!(
        pool.active_session_count().await,
        8,
        "still capped at 8 after new root"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_ttl_reaps_on_access_and_keeps_fresh_sessions() {
    let fx = Fixture::new();
    fx.mkdirs(&["proj"]);
    fx.write("proj/a.rs", "fn a() {}\n");
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let cfg = LspPoolConfig {
        idle_ttl: std::time::Duration::from_secs(600),
        ..LspPoolConfig::default()
    };
    let pool = pool_with(factory.clone(), cfg);
    let req = fx.req("proj/a.rs", "proj", &["proj"]);

    pool.check_after_edit(&req).await;
    pool.advance_idle_clock(std::time::Duration::from_secs(100));
    pool.check_after_edit(&req).await;
    assert_eq!(factory.launches(), 1, "within 600s TTL reuses warm session");

    pool.advance_idle_clock(std::time::Duration::from_secs(601));
    pool.check_after_edit(&req).await;
    assert_eq!(
        factory.launches(),
        2,
        "past TTL reaps idle session and starts fresh one"
    );
    assert_eq!(
        factory.session(0).shutdown_calls.load(Ordering::SeqCst),
        1,
        "idle-evicted session shut down"
    );
    assert_eq!(pool.active_session_count().await, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_checks_for_same_document_are_serialized() {
    let fx = Fixture::new();
    fx.mkdirs(&["proj"]);
    fx.write("proj/a.rs", "fn a() {}\n");
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let pool = Arc::new(pool_with(factory.clone(), LspPoolConfig::default()));
    let req = fx.req("proj/a.rs", "proj", &["proj"]);

    let p1 = {
        let pool = pool.clone();
        let req = req.clone();
        tokio::spawn(async move { pool.check_after_edit(&req).await })
    };
    let p2 = {
        let pool = pool.clone();
        let req = req.clone();
        tokio::spawn(async move { pool.check_after_edit(&req).await })
    };
    p1.await.expect("task 1 join");
    p2.await.expect("task 2 join");
    assert_eq!(factory.launches(), 1);
    assert_eq!(
        factory.session(0).max_concurrent.load(Ordering::SeqCst),
        1,
        "same document never checked concurrently on one session"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_all_closes_all_sessions_and_clears_pool() {
    let fx = Fixture::new();
    fx.mkdirs(&["r1", "r2"]);
    fx.write("r1/a.rs", "fn a() {}\n");
    fx.write("r2/a.rs", "fn a() {}\n");
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let pool = pool_with(factory.clone(), LspPoolConfig::default());
    pool.check_after_edit(&fx.req("r1/a.rs", "r1", &["r1", "r2"]))
        .await;
    pool.check_after_edit(&fx.req("r2/a.rs", "r2", &["r1", "r2"]))
        .await;
    assert_eq!(pool.active_session_count().await, 2);

    pool.shutdown_all().await;
    assert_eq!(pool.active_session_count().await, 0);
    assert_eq!(factory.session(0).shutdown_calls.load(Ordering::SeqCst), 1);
    assert_eq!(factory.session(1).shutdown_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_errors_and_start_failures_degrade_without_blocking_edits() {
    let fx = Fixture::new();
    fx.mkdirs(&["proj"]);
    fx.write("proj/a.rs", "fn a() {}\n");
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(DocumentCheckOutcome {
        status: CheckStatus::Clean,
        items: Vec::new(),
    })));
    let pool = pool_with(factory.clone(), LspPoolConfig::default());
    let req = fx.req("proj/a.rs", "proj", &["proj"]);

    factory.fail_next_start.store(1, Ordering::SeqCst);
    let fail_start = pool.check_after_edit(&req).await;
    assert_eq!(fail_start.status, CheckStatus::Skipped);
    assert_eq!(fail_start.notice, None);
    assert_eq!(factory.launches(), 0);

    pool.check_after_edit(&req).await;
    assert_eq!(factory.launches(), 1);
    factory.push_reply(FakeReply::FailClosed);
    let closed = pool.check_after_edit(&req).await;
    assert_eq!(closed.status, CheckStatus::Skipped);
    assert_eq!(closed.notice, None);
    pool.check_after_edit(&req).await;
    assert_eq!(
        factory.launches(),
        2,
        "dead closed session replaced on next check"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_file_is_skipped_without_spawning_server() {
    let fx = Fixture::new();
    fx.mkdirs(&["proj"]);
    fx.write("proj/big.rs", &"a".repeat(256));
    let factory = Arc::new(FakeFactory::new(FakeReply::Outcome(clean_outcome())));
    let cfg = LspPoolConfig {
        max_file_bytes: 64,
        ..LspPoolConfig::default()
    };
    let pool = pool_with(factory.clone(), cfg);
    let out = pool
        .check_after_edit(&fx.req("proj/big.rs", "proj", &["proj"]))
        .await;
    assert_eq!(out.status, CheckStatus::Skipped);
    assert_eq!(
        factory.launches(),
        0,
        "oversized file never spawns language server"
    );
}
