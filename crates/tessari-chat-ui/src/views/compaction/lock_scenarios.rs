//! TDD tests for terminal chat lock in UI (`terminal_chat_lock` filter).

use std::sync::Arc;

use gpui::{Modifiers, TestAppContext};

use crate::app::Message;
use crate::send_queue::SendQueue;
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::test_store::sample_chat;
use crate::views::RootView;

fn mount_lock_view(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut gpui::VisualTestContext,
    Arc<QueueWindowStore>,
    tessari_chat_types::ChatId,
) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let store = Arc::new(QueueWindowStore::new(chat.clone()));
    let in_view = store.clone();
    cx.update(gpui_component::init);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(cid);
        cx.notify();
    });
    vtc.run_until_parked();
    (view, vtc, store, cid)
}

#[test]
fn terminal_chat_lock_pure_send_queue_holds_items_and_never_drains() {
    let mut q = SendQueue::new();
    let cid = tessari_chat_types::ChatId::new();
    let control = tessari_chat_types::ChatId::new();
    q.enqueue(cid, "held text".to_string(), Vec::new(), None);
    q.enqueue_command(cid, "/held-cmd".to_string(), Vec::new());
    q.enqueue(control, "control item".to_string(), Vec::new(), None);

    q.set_terminal_locked(cid, true);
    assert!(q.is_terminal_locked(cid));
    assert_eq!(
        q.on_turn_quiesced(cid, true),
        None,
        "locked chat quiescence drains 0 items"
    );
    assert!(
        q.kick_if_idle(cid, false).is_empty(),
        "locked chat kick_if_idle dispatches 0 items"
    );
    assert!(
        q.send_all(cid, false).is_empty(),
        "Send all on locked chat drains 0 items"
    );
    assert_eq!(
        q.items(cid).len(),
        2,
        "locked queue items stay held, never lost"
    );
    assert!(q.loss_accounting_holds());

    assert_eq!(
        q.kick_if_idle(control, false).len(),
        1,
        "non-terminal control chat still drains"
    );
}

#[test]
fn terminal_chat_lock_banner_text_names_reason_and_remedy() {
    let txt = crate::views::root::composer_terminal_banner::terminal_lock_banner_text(
        "provider terminal overflow",
    );
    assert!(
        txt.contains("provider terminal overflow"),
        "banner carries reason: {txt}"
    );
    assert!(
        txt.to_lowercase().contains("new chat"),
        "banner suggests new chat action: {txt}"
    );
}

#[gpui::test]
fn terminal_chat_lock_composer_and_queue_blocked_with_banner_and_new_chat_button(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store, cid) = mount_lock_view(cx);
    view.update(vtc, |v, cx| {
        v.send_queue
            .enqueue(cid, "already queued 1".to_string(), Vec::new(), None);
        v.send_queue
            .enqueue(cid, "already queued 2".to_string(), Vec::new(), None);
        v.dispatch(
            Message::TerminalChatLockState {
                chat_id: cid,
                reason: Some("terminal overflow reached".to_string()),
            },
            cx,
        );
        cx.notify();
    });
    vtc.update(|window, cx| window.draw(cx).clear(cx));
    vtc.run_until_parked();

    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer.update(cx, |i, cx| {
                i.set_value("user after lock".to_string(), window, cx)
            });
            v.dispatch(Message::DraftChanged("user after lock".to_string()), cx);
            v.send_draft(window, cx);
            v.enqueue_or_begin(
                Some(cid),
                "enqueue attempt".to_string(),
                Vec::new(),
                None,
                cx,
            );
        });
    });
    vtc.run_until_parked();
    vtc.update(|window, cx| window.draw(cx).clear(cx));

    assert_eq!(
        store.sent_log().len(),
        0,
        "0 model turns started from composer on locked chat"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.len(cid)),
        2,
        "0 new items enqueued from composer into locked chat queue"
    );
    assert!(
        vtc.debug_bounds("terminal-lock-banner").is_some(),
        "terminal lock banner with reason visible"
    );
    assert!(
        vtc.debug_bounds("terminal-lock-new-chat").is_some(),
        "action button to start a new chat visible"
    );

    let btn = vtc
        .debug_bounds("terminal-lock-new-chat")
        .expect("new chat button bounds");
    vtc.simulate_click(btn.center(), Modifiers::default());
    vtc.run_until_parked();
    vtc.run_until_parked();
    assert!(
        view.read_with(vtc, |v, _| v.state.current != Some(cid)),
        "New chat action navigates away from locked chat"
    );
}

#[gpui::test]
fn terminal_chat_lock_restores_from_store_on_fresh_root_view_mount(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let store = Arc::new(QueueWindowStore::new(chat.clone()));
    if let Ok(mut g) = store.terminal_lock_reason.lock() {
        *g = Some("persisted overflow after restart".to_string());
    }
    let in_view = store.clone();
    cx.update(gpui_component::init);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.dispatch(Message::SelectChat(cid), cx);
    });
    vtc.run_until_parked();
    vtc.run_until_parked();

    assert!(
        view.read_with(vtc, |v, _| v.is_chat_terminal_locked(cid)),
        "persisted terminal lock reloaded from store on fresh view mount"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.terminal_overflow_reason.clone())
            .as_deref(),
        Some("persisted overflow after restart")
    );

    view.update(vtc, |v, cx| {
        v.begin_reply_for(
            Some(cid),
            "must not start after reload".to_string(),
            Vec::new(),
            None,
            cx,
        );
    });
    vtc.run_until_parked();
    assert_eq!(
        store.sent_log().len(),
        0,
        "0 stream replies on reloaded locked chat"
    );
}

#[test]
fn terminal_chat_lock_state_isolated_between_chats() {
    let a = tessari_chat_types::ChatId::new();
    let b = tessari_chat_types::ChatId::new();
    let mut st = crate::app::AppState {
        current: Some(b),
        ..Default::default()
    };
    st.update(Message::TerminalChatLockState {
        chat_id: a,
        reason: Some("A terminal".to_string()),
    });
    assert_eq!(
        st.terminal_overflow_by_chat.get(&a).map(|s| s.as_str()),
        Some("A terminal")
    );
    assert_eq!(
        st.terminal_overflow_reason, None,
        "viewing chat B is not locked by chat A lock event"
    );
}
