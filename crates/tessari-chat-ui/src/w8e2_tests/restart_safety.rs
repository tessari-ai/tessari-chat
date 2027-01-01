//! Restart / hydration race safety tests for send queue and pending user bubble (`queue_restart_safety`).

use std::sync::Arc;

use gpui::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use crate::app::{AppState, Message};
use crate::send_queue::{QueueChatSnapshot, QueueItemSnapshot};
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::RootView;

fn chat_with_msgs(title: &str, texts: &[&str]) -> Chat {
    chat_with_id(title, texts, ChatId::new())
}

fn chat_with_id(title: &str, texts: &[&str], cid: ChatId) -> Chat {
    let base = std::time::SystemTime::now();
    let msgs: Vec<ChatMessage> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let ts = base + std::time::Duration::from_millis(i as u64 * 10);
            ChatMessage::new(MessageId::new(), cid, Role::User, *t, ts).expect("msg")
        })
        .collect();
    Chat::from_parts(
        cid,
        title.to_string(),
        base,
        base + std::time::Duration::from_secs(1),
        msgs,
        None,
        None,
    )
}

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        let _ = window.draw(cx);
    });
}

fn mount_root(
    cx: &mut TestAppContext,
    store: Arc<QueueWindowStore>,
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
    draw_now(vtc);
    (view, vtc)
}

fn qitem(id: u64, cid: ChatId, text: &str) -> QueueItemSnapshot {
    QueueItemSnapshot {
        id,
        chat_id: cid.to_string(),
        text: text.to_string(),
        attachments: Vec::new(),
        skill: None,
        compact: false,
        raw_command: None,
    }
}

fn queue_texts(view: &Entity<RootView>, vtc: &VisualTestContext, cid: ChatId) -> Vec<String> {
    view.read_with(vtc, |v, _| {
        v.send_queue
            .items(cid)
            .into_iter()
            .map(|i| i.text)
            .collect()
    })
}

fn persisted_texts(store: &QueueWindowStore, cid: ChatId) -> Vec<String> {
    store
        .persisted_queue_for_test(cid)
        .map(|s| s.items.into_iter().map(|i| i.text).collect())
        .unwrap_or_default()
}

#[gpui::test]
fn queue_restart_safety_new_enqueue_during_inflight_hydrate_survives(cx: &mut TestAppContext) {
    let ca = chat_with_msgs("A", &["старый чат"]);
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    store.seed_queue_snapshot_for_test(QueueChatSnapshot {
        chat_id: a_id.to_string(),
        revision: 9,
        items: vec![qitem(41, a_id, "СТАРОЕ сообщение про сжатие контекста")],
    });

    let (view, vtc) = mount_root(cx, store.clone());
    let gate_tx = store.gate_queue_load_for_test(a_id);
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.dispatch(Message::ReplyStarted, cx);
        v.enqueue_or_begin(
            Some(a_id),
            "НОВОЕ сообщение пользователя".to_string(),
            Vec::new(),
            None,
            cx,
        );
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }

    let _ = gate_tx.send(());
    for _ in 0..8 {
        vtc.run_until_parked();
    }

    let expected = vec!["НОВОЕ сообщение пользователя".to_string()];
    assert_eq!(
        queue_texts(&view, vtc, a_id),
        expected,
        "late hydration from prior session must NOT overwrite the new user message"
    );
    assert_eq!(
        persisted_texts(&store, a_id),
        expected,
        "persisted DB queue must hold the new message, never stale pre-restart items"
    );
    assert!(
        !store
            .sent_log()
            .iter()
            .any(|(_, t)| t.contains("СТАРОЕ сообщение про сжатие")),
        "stale pre-restart message must never be sent to the model instead of new input"
    );
}

#[gpui::test]
fn queue_restart_safety_busy_send_draft_persists_before_any_further_dispatch(
    cx: &mut TestAppContext,
) {
    let ca = chat_with_msgs("A", &["первое"]);
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    let (view, vtc) = mount_root(cx, store.clone());

    view.update(vtc, |v, cx| {
        v.state.current = Some(a_id);
        v.dispatch(Message::ReplyStarted, cx);
    });
    vtc.run_until_parked();

    let text = "сообщение в очередь при busy".to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(&text, window, cx));
            v.dispatch(Message::DraftChanged(text.clone()), cx);
            v.send_draft(window, cx);
        });
    });
    for _ in 0..4 {
        vtc.run_until_parked();
    }

    assert!(
        persisted_texts(&store, a_id).contains(&text),
        "queued composer send must be persisted immediately, not only on a later unrelated dispatch"
    );
}

#[gpui::test]
fn queue_restart_safety_direct_send_during_hydrate_keeps_stale_items_out(cx: &mut TestAppContext) {
    let ca = chat_with_msgs("A", &["первое"]);
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    store.seed_queue_snapshot_for_test(QueueChatSnapshot {
        chat_id: a_id.to_string(),
        revision: 12,
        items: vec![qitem(77, a_id, "СТАРЫЙ пункт очереди про сжатие")],
    });
    let (view, vtc) = mount_root(cx, store.clone());
    let gate_tx = store.gate_queue_load_for_test(a_id);

    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.begin_reply_for(
            Some(a_id),
            "НОВОЕ прямое сообщение".to_string(),
            Vec::new(),
            None,
            cx,
        );
    });
    vtc.run_until_parked();

    let _ = gate_tx.send(());
    for _ in 0..6 {
        vtc.run_until_parked();
    }

    let items = queue_texts(&view, vtc, a_id);
    assert!(
        !items.iter().any(|t| t.contains("СТАРЫЙ пункт")),
        "after user already sent a new message, stale DB queue items must not be injected into chat queue"
    );
}

#[test]
fn queue_restart_safety_chat_upsert_keeps_pending_until_echo_persisted() {
    let mut ca = chat_with_msgs("A", &["первое"]);
    let a_id = ca.id();
    let mut st = AppState::default();
    st.update(Message::ChatsLoaded(vec![ca.clone()]));
    st.update(Message::SelectChat(a_id));
    st.update(Message::PendingUser(Some(
        "новое сообщение пользователя".to_string(),
    )));

    ca.set_project_id(None);
    st.update(Message::ChatUpserted(ca.clone()));
    assert_eq!(
        st.pending_user.as_deref(),
        Some("новое сообщение пользователя"),
        "ChatUpserted without the pending user message must not clear the optimistic bubble"
    );

    let echo = chat_with_id("A", &["первое", "новое сообщение пользователя"], a_id);
    st.update(Message::ChatUpserted(echo));
    assert_eq!(
        st.pending_user, None,
        "once persisted user echo is present, optimistic bubble is replaced"
    );
}

#[test]
fn queue_restart_safety_stale_chat_upsert_does_not_drop_newer_rows() {
    let fresh = chat_with_msgs("A", &["первое", "новое сообщение"]);
    let a_id = fresh.id();
    let stale = chat_with_id("A", &["первое"], a_id);
    let mut st = AppState {
        current: Some(a_id),
        chats: vec![fresh],
        ..Default::default()
    };
    st.update(Message::ChatUpserted(stale));
    let msgs = st.chats.iter().find(|c| c.id() == a_id).unwrap().messages();
    assert_eq!(
        msgs.len(),
        2,
        "stale ChatUpserted snapshot must not clobber newer in-memory chat messages (CB-09 parity)"
    );
}

#[gpui::test]
fn queue_restart_safety_queued_message_is_visible_in_chat_history_area(cx: &mut TestAppContext) {
    let ca = chat_with_msgs("A", &["первое"]);
    let a_id = ca.id();
    let store = Arc::new(QueueWindowStore::new(ca));
    let (view, vtc) = mount_root(cx, store);

    view.update(vtc, |v, cx| {
        v.state.current = Some(a_id);
        v.dispatch(Message::ReplyStarted, cx);
        v.enqueue_or_begin(
            Some(a_id),
            "Видимое сообщение в очереди".to_string(),
            Vec::new(),
            None,
            cx,
        );
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);

    let qid = view.read_with(vtc, |v, _| {
        v.send_queue.items(a_id).first().map(|i| i.id).unwrap_or(0)
    });
    assert!(qid > 0, "sanity: message is queued while turn busy");
    // User directive 2027-01-01 (verbatim: «что вот эта за хрень в чате я никогде не хочу это так видеть в чате»):
    // queue items never render as message cards in chat; they remain visible in the compact queue bar/popover.
    assert!(
        vtc.debug_bounds("send-queue-pill").is_some()
            || vtc.debug_bounds("send-queue-popover").is_some(),
        "queued message must be visible via compact queue bar/popover (never vanish from view)"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.items(a_id).len()),
        1,
        "queued item remains in queue"
    );
}
