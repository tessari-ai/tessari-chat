//! RootView persistence queue tests (`queue_persistence` filter).

use std::sync::Arc;

use gpui::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use crate::app::Message;
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::RootView;

use crate::send_queue::{DrainMode, QueueChatSnapshot, QueueEffect, QueueItemSnapshot};
fn chat_simple(title: &str, marker: &str) -> Chat {
    let cid = ChatId::new();
    let now = std::time::SystemTime::now();
    let u = ChatMessage::new(MessageId::new(), cid, Role::User, marker, now).expect("u");
    Chat::from_parts(cid, title.to_string(), now, now, vec![u], None, None)
}

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        let _ = window.draw(cx);
    });
}

fn mount_root(
    cx: &mut TestAppContext,
    store: Arc<QueueWindowStore>,
    start_chat: Option<ChatId>,
) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let slot: std::rc::Rc<std::cell::RefCell<Option<Entity<RootView>>>> =
        std::rc::Rc::new(std::cell::RefCell::new(None));
    let slot_in = slot.clone();
    let (_r, vtc) = cx.add_window_view(move |window, cx| {
        let view = cx.new(|cx| RootView::new(store, window, cx));
        *slot_in.borrow_mut() = Some(view.clone());
        gpui_component::Root::new(view, window, cx)
    });
    let view = slot.borrow().clone().expect("view");
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = start_chat;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

#[gpui::test]
fn queue_persistence_enqueue_flush_dispatch_removes_and_restart_keeps_only_unsent(
    cx: &mut TestAppContext,
) {
    let ca = chat_simple("Chat A", "hello A");
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    let (view, vtc) = mount_root(cx, store.clone(), Some(a_id));

    view.update(vtc, |v, cx| {
        v.send_queue
            .enqueue(a_id, "first queued msg".to_string(), Vec::new(), None);
        v.send_queue
            .enqueue(a_id, "second queued msg".to_string(), Vec::new(), None);
        v.flush_send_queue_persistence(cx);
    });
    vtc.run_until_parked();

    let saved = store.persisted_queue_for_test(a_id);
    assert!(
        saved.is_some(),
        "queue mutation flush writes snapshot to persistent store"
    );
    assert_eq!(saved.map(|s| s.items.len()), Some(2));

    // Dispatch first item through queue transition + single launch funnel.
    let id0 = view.read_with(vtc, |v, _| {
        v.send_queue.items(a_id).first().map(|i| i.id).unwrap_or(0)
    });
    let effects = view.update(vtc, |v, _| v.send_queue.send_now(a_id, id0, false));
    for eff in effects {
        if let QueueEffect::Start(item) = eff {
            view.update(vtc, |v, cx| v.launch_queued(item, cx));
        }
    }
    view.update(vtc, |v, cx| v.flush_send_queue_persistence(cx));
    vtc.run_until_parked();

    let after = store
        .persisted_queue_for_test(a_id)
        .expect("snapshot still persisted");
    assert_eq!(
        after.items.len(),
        1,
        "dispatched item deleted from persistent store"
    );
    assert_eq!(after.items[0].text, "second queued msg");

    // Simulate full app restart: brand-new RootView with clean memory over same persisted store.
    let (view2, vtc2) = mount_root(cx, store.clone(), None);
    view2.update(vtc2, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    for _ in 0..6 {
        vtc2.run_until_parked();
    }
    let restored = view2.read_with(vtc2, |v, _| {
        v.send_queue
            .items(a_id)
            .iter()
            .map(|i| i.text.clone())
            .collect::<Vec<_>>()
    });
    assert_eq!(
        restored,
        vec!["second queued msg".to_string()],
        "after restart only unsent item restored; sent item never resurrected"
    );
}

#[gpui::test]
fn queue_persistence_strict_per_chat_scope_and_paused_mode_on_open(cx: &mut TestAppContext) {
    let ca = chat_simple("Chat A", "A");
    let cb = chat_simple("Chat B", "B");
    let a_id = ca.id();
    let b_id = cb.id();
    let store = Arc::new(QueueWindowStore::new(ca.clone()));

    let mk_item = |id: u64, c: ChatId, t: &str| QueueItemSnapshot {
        id,
        chat_id: c.to_string(),
        text: t.to_string(),
        attachments: Vec::new(),
        skill: None,
        compact: false,
        raw_command: None,
    };
    let snap_a = QueueChatSnapshot {
        chat_id: a_id.to_string(),
        revision: 7,
        items: vec![
            mk_item(1, a_id, "A persisted 1"),
            mk_item(2, a_id, "A persisted 2"),
        ],
    };
    let snap_b = QueueChatSnapshot {
        chat_id: b_id.to_string(),
        revision: 4,
        items: vec![mk_item(3, b_id, "B persisted 1")],
    };
    store.seed_queue_snapshot_for_test(snap_a.clone());
    store.seed_queue_snapshot_for_test(snap_b.clone());

    let (view, vtc) = mount_root(cx, store, None);
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let a_texts = view.read_with(vtc, |v, _| {
        v.send_queue
            .items(a_id)
            .iter()
            .map(|i| i.text.clone())
            .collect::<Vec<_>>()
    });
    assert_eq!(
        a_texts.len(),
        2,
        "opening chat A restores A's 2 persisted items"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.items(b_id).len()),
        0,
        "opening chat A never loads chat B items into A view memory under B or vice versa"
    );
    assert!(
        view.read_with(vtc, |v, _| matches!(
            v.send_queue.mode(a_id),
            DrainMode::Paused
        )),
        "restored queue stays paused on open (no silent auto-fire after restart)"
    );

    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(b_id), cx));
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.items(b_id).len()),
        1,
        "switching to B restores B's 1 item"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.items(a_id).len()),
        2,
        "A's queue intact after switching to B"
    );

    let bad = view.update(vtc, |v, _| v.send_queue.restore_snapshot(b_id, snap_a));
    assert!(
        bad.is_err(),
        "mismatched foreign chat snapshot rejected by restore_snapshot"
    );
}
