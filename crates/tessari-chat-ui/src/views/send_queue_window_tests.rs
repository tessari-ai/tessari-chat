//! Headless `RootView` window tests for per-`ChatId` FIFO queue wiring (`MQ2`).

use std::sync::Arc;

use gpui::{Entity, Focusable, TestAppContext, VisualTestContext};

use super::RootView;
use crate::app::{Message, NavSection};
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::test_store::sample_chat;
use tessari_chat_types::ChatId;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn window_handle(vtc: &mut VisualTestContext) -> gpui::AnyWindowHandle {
    vtc.update(|window, _cx| window.window_handle())
}

fn mount(
    cx: &mut TestAppContext,
    chats: Vec<tessari_chat_core::chats::Chat>,
) -> (
    Entity<RootView>,
    &mut VisualTestContext,
    Arc<QueueWindowStore>,
) {
    cx.update(gpui_component::init);
    let first = chats.first().cloned().unwrap_or_else(|| sample_chat(1));
    let cid = first.id();
    let mut ws = QueueWindowStore::new(first);
    ws.inner.chats = chats;
    let store = Arc::new(ws);
    let in_view = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    draw_now(vtc);
    (view, vtc, store)
}

fn type_and_enter(view: &Entity<RootView>, vtc: &mut VisualTestContext, text: &str) {
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    let owned = text.to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(&owned, window, cx));
            v.dispatch(Message::DraftChanged(owned.clone()), cx);
        });
    });
    draw_now(vtc);
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "secondary-enter");
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn mq2_window_busy_composer_submits_enqueue_and_drain_one_by_one(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let (view, vtc, store) = mount(cx, vec![chat]);

    // First message while idle bypasses queue and starts turn 1 immediately.
    type_and_enter(&view, vtc, "first message");
    assert_eq!(store.sent_log(), vec![(cid, "first message".to_string())]);
    assert_eq!(store.open_turn_count(), 1);

    // 3 further submits while busy MUST enqueue and call stream_reply 0 times.
    type_and_enter(&view, vtc, "second queued");
    type_and_enter(&view, vtc, "third queued");
    type_and_enter(&view, vtc, "fourth queued");
    assert_eq!(
        store.sent_log(),
        vec![(cid, "first message".to_string())],
        "busy composer submits must NOT call stream_reply before turn 1 finishes"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.draft.clone()),
        "",
        "draft cleared on enqueue"
    );

    // Complete turn 1 -> item 2 dispatched automatically.
    store.close_turn(0, "reply-1");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        store.sent_log().len(),
        2,
        "turn 1 close dispatches item 2 only"
    );
    assert_eq!(store.sent_log()[1], (cid, "second queued".to_string()));
    assert_eq!(
        store.open_turn_count(),
        1,
        "item 3 not started while item 2 running"
    );

    store.close_turn(1, "reply-2");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(store.sent_log()[2], (cid, "third queued".to_string()));

    store.close_turn(2, "reply-3");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(store.sent_log()[3], (cid, "fourth queued".to_string()));

    store.close_turn(3, "reply-4");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(store.sent_log().len(), 4, "all drained exactly once");
    assert_eq!(
        store
            .inner
            .append_user_calls
            .lock()
            .map(|l| l.len())
            .unwrap_or(99),
        0,
        "RootView never calls append_user_message (stream_reply persists user row)"
    );
}

#[gpui::test]
fn mq2_window_switch_chat_during_busy_never_sends_into_wrong_chat(cx: &mut TestAppContext) {
    let chat_a = sample_chat(1);
    let chat_b = sample_chat(1);
    let (a_id, b_id) = (chat_a.id(), chat_b.id());
    let (view, vtc, store) = mount(cx, vec![chat_a, chat_b]);

    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    vtc.run_until_parked();
    type_and_enter(&view, vtc, "a-running");
    assert_eq!(store.sent_log(), vec![(a_id, "a-running".to_string())]);

    // Switch to chat B while A is still streaming -> B's composer submit queues under B's ChatId.
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(b_id), cx));
    vtc.run_until_parked();
    type_and_enter(&view, vtc, "b-from-b");
    // Switch back to A and queue a-queued and a-queued-2 under A.
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(a_id), cx));
    vtc.run_until_parked();
    type_and_enter(&view, vtc, "a-queued");
    type_and_enter(&view, vtc, "a-queued-2");

    assert_eq!(
        store.sent_log().len(),
        1,
        "no new stream started while A busy"
    );

    // Finish A's first turn -> A drains a-queued.
    store.close_turn(0, "a-reply-1");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(store.sent_log()[1], (a_id, "a-queued".to_string()));
    // Switch to B WHILE A's second queued turn is running -> A's remaining item must STILL go to A.
    view.update(vtc, |v, cx| v.dispatch(Message::SelectChat(b_id), cx));
    vtc.run_until_parked();
    store.close_turn(1, "a-reply-2");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        store.sent_log()[2],
        (a_id, "a-queued-2".to_string()),
        "A's queued item must carry A's chat_id even while user views B: {:?}",
        store.sent_log()
    );
    store.close_turn(2, "a-reply-3");
    vtc.run_until_parked();
    draw_now(vtc);
    let b_items: Vec<(ChatId, String)> = store
        .sent_log()
        .into_iter()
        .filter(|(c, _)| *c == b_id)
        .collect();
    assert_eq!(
        b_items,
        vec![(b_id, "b-from-b".to_string())],
        "B item dispatched only to B: {:?}",
        store.sent_log()
    );
}

#[gpui::test]
fn mq4_window_stream_error_advances_next_queued_per_operator_rule(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let store0 = QueueWindowStore::new(chat);
    cx.update(gpui_component::init);
    let store = Arc::new(store0);
    let in_view = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    draw_now(vtc);

    type_and_enter(&view, vtc, "err-first");
    type_and_enter(&view, vtc, "err-queued-1");
    type_and_enter(&view, vtc, "err-queued-2");
    assert_eq!(
        store.sent_log().len(),
        1,
        "queued items wait while turn 1 busy"
    );

    store.fail_turn(0, "backend unavailable");
    for _ in 0..8 {
        vtc.run_until_parked();
        draw_now(vtc);
    }

    // Operator contract 2026-12-31: turn stop/error does NOT leave queue hanging on
    // stop message — next queued item is taken. Only explicit human Stop pauses queue.
    let log = store.sent_log();
    assert!(
        log.iter().any(|(_, s)| s == "err-queued-1"),
        "next queued item must be taken from queue after stop/error: {log:?}"
    );
    assert_ne!(
        view.read_with(vtc, |v, _| v.send_queue.mode(cid)),
        crate::send_queue::DrainMode::Paused,
        "queue is not left Paused on non-user stop/error"
    );
}

#[gpui::test]
fn mq4_window_idle_send_bypasses_nonempty_paused_queue_immediately(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let (view, vtc, store) = mount(cx, vec![chat]);

    type_and_enter(&view, vtc, "busy-turn");
    type_and_enter(&view, vtc, "queued-old");
    assert_eq!(store.sent_log().len(), 1);
    assert_eq!(store.open_turn_count(), 1);

    // Press Stop on running turn -> pause remaining queue and finish cancelled stream.
    let stop_b = vtc
        .debug_bounds("stop-conversation")
        .unwrap_or_else(|| panic!("stop button bounds"));
    let pos = gpui::point(
        stop_b.origin.x + stop_b.size.width / 2.0,
        stop_b.origin.y + stop_b.size.height / 2.0,
    );
    vtc.simulate_click(pos, gpui::Modifiers::default());
    vtc.run_until_parked();
    store.close_turn(0, "stopped-partial");
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.len(cid)),
        1,
        "queued-old remains queued after Stop"
    );
    assert_eq!(store.sent_log().len(), 1);

    // Idle composer send MUST bypass queue immediately (send fresh text first, not queued-old).
    type_and_enter(&view, vtc, "fresh-idle-bypass");
    assert_eq!(
        store.sent_log().last().map(|x| x.1.as_str()),
        Some("fresh-idle-bypass"),
        "idle send bypasses non-empty paused queue with 0 queue wait"
    );
    assert_eq!(store.sent_log().len(), 2);
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.len(cid)),
        1,
        "bypassed queue untouched"
    );

    store.close_turn(1, "fresh-done");
    vtc.run_until_parked();
    draw_now(vtc);
    let _ = view;
}
