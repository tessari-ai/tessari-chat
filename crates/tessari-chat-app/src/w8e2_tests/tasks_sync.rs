//! App tests for versioned task KV persistence (`tasks_live_sync` filter).

use tessari_chat_types::ChatId;
use tessari_chat_ui::views::ChatStore as _;
use tessari_chat_ui::TaskItem;

use crate::cloud_engine_test_support::make_store;

fn ti(text: &str, done: bool) -> TaskItem {
    TaskItem {
        content: text.to_string(),
        done,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tasks_live_sync_legacy_kv_read_and_versioned_monotonic_write() {
    let (store, storage, _tmp) = make_store().await;
    let settings = storage.settings();
    let cid = ChatId::new();
    // Direct versioned KV helper roundtrip (RED fails on assertion here).
    let direct_seed = vec![ti("helper direct task", true)];
    let hrev =
        crate::store::skills_1::todo::save_chat_tasks_versioned(&settings, cid, &direct_seed, 0)
            .await
            .expect("helper versioned save");
    assert!(
        hrev >= 1,
        "direct helper versioned save returns positive revision (got {hrev})"
    );
    let (hrev_loaded, htasks_loaded) =
        crate::store::skills_1::todo::load_chat_tasks_versioned(&settings, cid)
            .await
            .expect("helper versioned load");
    assert_eq!(hrev_loaded, hrev);
    assert_eq!(htasks_loaded, direct_seed);
    let legacy = vec![ti("legacy one", false), ti("legacy two", true)];
    let key = format!("chat_todo:{cid}");
    settings
        .set(&key, &legacy)
        .await
        .expect("seed legacy plain Vec KV");

    // Old unversioned reader still sees legacy data.
    let old_read = store.chat_tasks(cid).await.expect("legacy chat_tasks");
    assert_eq!(old_read, legacy, "legacy Vec<TaskItem> KV value readable");

    // First versioned save assigns positive revision and is readable by BOTH new and old readers.
    let updated = vec![ti("updated v1 a", true), ti("updated v1 b", false)];
    let rev1 = store
        .save_chat_tasks_with_rev(cid, updated.clone(), 0)
        .await
        .expect("save v1");
    assert!(
        rev1 >= 1,
        "versioned save returns positive KV revision (got {rev1})"
    );
    let (got_rev, got_tasks) = store
        .chat_tasks_with_rev(cid)
        .await
        .expect("load versioned");
    assert_eq!(got_rev, rev1);
    assert_eq!(got_tasks, updated);
    assert_eq!(
        store
            .chat_tasks(cid)
            .await
            .expect("old reader after versioned save"),
        updated,
        "legacy chat_tasks reads versioned KV format too"
    );

    // Second write advances revision.
    let v2 = vec![ti("v2 item", false)];
    let rev2 = store
        .save_chat_tasks_with_rev(cid, v2.clone(), 0)
        .await
        .expect("save v2");
    assert!(
        rev2 > rev1,
        "revision increases monotonically ({rev1} -> {rev2})"
    );

    // Stale write based on older revision (min/base rev = rev1 < current rev2) rejected without overwriting.
    let _ = store
        .save_chat_tasks_with_rev(cid, vec![ti("stale data", false)], rev1)
        .await
        .expect("stale attempt returns current rev");
    let (after_rev, after_tasks) = store
        .chat_tasks_with_rev(cid)
        .await
        .expect("load after stale");
    assert_eq!(
        after_rev, rev2,
        "stale write does not bump/overwrite current revision"
    );
    assert_eq!(
        after_tasks, v2,
        "stale write does not overwrite newer tasks"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tasks_live_sync_kv_chat_isolation_and_monotonic_revisions() {
    let (store, _storage, _tmp) = make_store().await;
    let a = ChatId::new();
    let b = ChatId::new();
    let ta1 = vec![ti("task A1", false)];
    let tb1 = vec![ti("task B1 done", true)];

    let ra1 = store
        .save_chat_tasks_with_rev(a, ta1.clone(), 0)
        .await
        .expect("save A");
    assert!(ra1 >= 1, "A initial revision positive");
    store
        .save_chat_tasks_with_rev(b, tb1.clone(), 0)
        .await
        .expect("save B");

    assert_eq!(
        store.chat_tasks(a).await.expect("A tasks"),
        ta1,
        "A reads only A tasks"
    );
    assert_eq!(
        store.chat_tasks(b).await.expect("B tasks"),
        tb1,
        "B reads only B tasks"
    );

    let ta2 = vec![ti("task A2 updated", true)];
    let ra2 = store
        .save_chat_tasks_with_rev(a, ta2.clone(), 0)
        .await
        .expect("save A2");
    assert!(ra2 > ra1, "A second revision strictly larger than first");
    let (rb_after, tb_after) = store
        .chat_tasks_with_rev(b)
        .await
        .expect("B after A update");
    assert_eq!(tb_after, tb1, "B tasks unchanged by A save");
    assert_eq!(rb_after, 1, "B revision untouched by A save");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tasks_live_sync_store_trait_task_write_floor_and_roundtrip() {
    let (store, _storage, _tmp) = make_store().await;
    let cid = ChatId::new();
    let tasks = vec![ti("floor task one", true), ti("floor task two", false)];
    let rev = store
        .save_chat_tasks_with_rev(cid, tasks.clone(), 10)
        .await
        .expect("save with floor");
    assert!(
        rev >= 10,
        "explicit min_revision floor respected (got {rev})"
    );
    let (got_rev, got) = store.chat_tasks_with_rev(cid).await.expect("read with rev");
    assert_eq!(got_rev, rev);
    assert_eq!(got, tasks, "TaskItem fields roundtrip exactly");
}
