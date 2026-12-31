//! App tests for persistent per-chat send queue KV (`queue_persistence` filter).

use tessari_chat_types::ChatId;
use tessari_chat_ui::send_queue::{DrainMode, QueueChatSnapshot, QueueItemSnapshot, SendQueue};
use tessari_chat_ui::views::ChatStore as _;

use crate::cloud_engine_test_support::make_store;

fn qitem(id: u64, chat: ChatId, text: &str) -> QueueItemSnapshot {
    QueueItemSnapshot {
        id,
        chat_id: chat.to_string(),
        text: text.to_string(),
        attachments: Vec::new(),
        skill: None,
        compact: false,
        raw_command: None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_persistence_kv_scoped_per_chat_dispatch_removes_and_stale_write_ignored() {
    let (store, _storage, _tmp) = make_store().await;
    let a = ChatId::new();
    let b = ChatId::new();
    let i1 = qitem(1, a, "A first queued message");
    let i2 = qitem(2, a, "A second queued message");
    let ib = qitem(9, b, "B only queued message");

    let snap_a = QueueChatSnapshot {
        chat_id: a.to_string(),
        revision: 1,
        items: vec![i1.clone(), i2.clone()],
    };
    let snap_b = QueueChatSnapshot {
        chat_id: b.to_string(),
        revision: 1,
        items: vec![ib.clone()],
    };
    assert!(store.save_send_queue_snapshot(snap_a.clone()).await.is_ok());
    assert!(store.save_send_queue_snapshot(snap_b.clone()).await.is_ok());

    let la = store
        .load_send_queue_snapshot(a)
        .await
        .expect("load A")
        .expect("A persisted");
    assert_eq!(
        la.items.len(),
        2,
        "A persisted queue roundtrips from storage"
    );
    let lb = store
        .load_send_queue_snapshot(b)
        .await
        .expect("load B")
        .expect("B persisted");
    assert_eq!(lb.items.len(), 1);
    assert_eq!(
        lb.items[0].text, "B only queued message",
        "B never sees A items"
    );

    // Simulate item 1 dispatched: removed from persisted snapshot at revision 2.
    let post_dispatch = QueueChatSnapshot {
        chat_id: a.to_string(),
        revision: 2,
        items: vec![i2.clone()],
    };
    store
        .save_send_queue_snapshot(post_dispatch)
        .await
        .expect("save rev 2");
    let after_send = store
        .load_send_queue_snapshot(a)
        .await
        .expect("load after send")
        .expect("present");
    assert_eq!(after_send.revision, 2);
    assert_eq!(
        after_send.items.len(),
        1,
        "dispatched item deleted from persisted queue"
    );
    assert_eq!(after_send.items[0].text, "A second queued message");

    // Late stale write of rev 1 (containing dispatched item) must NOT resurrect it.
    store
        .save_send_queue_snapshot(snap_a)
        .await
        .expect("stale save attempt");
    let after_stale = store
        .load_send_queue_snapshot(a)
        .await
        .expect("load after stale")
        .expect("present");
    assert_eq!(
        after_stale.revision, 2,
        "monotonic revision blocks stale write"
    );
    assert_eq!(
        after_stale.items.len(),
        1,
        "dispatched item not resurrected by late stale write"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_persistence_rejects_cross_chat_items_and_restores_paused_in_memory() {
    let (store, _storage, _tmp) = make_store().await;
    let a = ChatId::new();
    let b = ChatId::new();
    let snap_a = QueueChatSnapshot {
        chat_id: a.to_string(),
        revision: 3,
        items: vec![
            qitem(11, a, "one"),
            qitem(12, a, "two"),
            qitem(13, a, "three"),
        ],
    };
    let mut q = SendQueue::new();
    let restored = q.restore_snapshot(a, snap_a.clone());
    assert!(
        restored.is_ok(),
        "valid own-chat snapshot restores: {restored:?}"
    );
    assert_eq!(
        restored.unwrap_or_default(),
        3,
        "restore returns restored item count"
    );
    assert_eq!(q.len(a), 3);
    assert!(
        matches!(q.mode(a), DrainMode::Paused),
        "restored queue restored paused so restart never auto-fires"
    );
    assert!(
        q.loss_accounting_holds(),
        "restored items counted in enqueued_total so loss holds"
    );

    assert!(
        q.restore_snapshot(b, snap_a).is_err(),
        "snapshot chat_id mismatch with target chat rejected"
    );
    assert_eq!(
        q.len(b),
        0,
        "foreign restore leaves target chat queue untouched"
    );

    let bad_store = QueueChatSnapshot {
        chat_id: a.to_string(),
        revision: 1,
        items: vec![qitem(99, b, "foreign item text")],
    };
    assert!(
        store.save_send_queue_snapshot(bad_store).await.is_err(),
        "real store rejects cross-chat item payloads"
    );
}
