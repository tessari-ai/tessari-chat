//! `/compact` must enter `SendQueue` instead of executing concurrently with an active turn.

use std::sync::Arc;

use gpui::{Entity, Focusable, TestAppContext, VisualTestContext};

use crate::app::Message;
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::root::RootView;
use crate::views::test_store::sample_chat;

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
    chat: tessari_chat_core::chats::Chat,
) -> (
    Entity<RootView>,
    &mut VisualTestContext,
    Arc<QueueWindowStore>,
) {
    cx.update(gpui_component::init);
    let cid = chat.id();
    let mut ws = QueueWindowStore::new(chat);
    ws.inner.chats = vec![ws
        .inner
        .chats
        .first()
        .cloned()
        .unwrap_or_else(|| sample_chat(1))];
    let store = Arc::new(ws);
    let in_view = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = Some(cid);
        cx.notify();
    });
    draw_now(vtc);
    (view, vtc, store)
}

fn submit_text(view: &Entity<RootView>, vtc: &mut VisualTestContext, text: &str) {
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    let owned = text.to_string();
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(&owned, window, cx));
            v.dispatch(Message::DraftChanged(owned.clone()), cx);
            v.send_draft(window, cx);
        });
    });
    vtc.run_until_parked();
    vtc.run_until_parked();
    draw_now(vtc);
}

fn compact_calls(store: &QueueWindowStore) -> usize {
    store
        .inner
        .compact_calls
        .lock()
        .map(|c| c.len())
        .unwrap_or(0)
}

#[gpui::test]
fn compact_while_busy_waits_in_queue_until_turn_finishes(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let (view, vtc, store) = mount(cx, chat);

    submit_text(&view, vtc, "running turn");
    assert_eq!(store.sent_log(), vec![(cid, "running turn".to_string())]);
    assert_eq!(store.open_turn_count(), 1);

    submit_text(&view, vtc, "/compact");
    assert_eq!(
        compact_calls(&store),
        0,
        "compact must NOT run immediately while a turn is active"
    );
    assert_eq!(view.read_with(vtc, |v, _| v.send_queue.len(cid)), 1);
    assert!(view.read_with(vtc, |v, _| v.send_queue.items(cid)[0].compact));
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.draft.clone()),
        "",
        "composer draft cleared on queue"
    );

    submit_text(&view, vtc, "after compact");
    assert_eq!(
        store.sent_log().len(),
        1,
        "after-compact message also queued behind busy turn"
    );
    assert_eq!(view.read_with(vtc, |v, _| v.send_queue.len(cid)), 2);

    store.close_turn(0, "reply-1");
    for _ in 0..4 {
        vtc.run_until_parked();
        draw_now(vtc);
    }

    assert_eq!(
        compact_calls(&store),
        0,
        "plain text queued after /compact drains before the command per user priority rule"
    );
    assert_eq!(
        store.sent_log(),
        vec![
            (cid, "running turn".to_string()),
            (cid, "after compact".to_string())
        ],
        "plain text message runs next after turn 0"
    );
    assert_eq!(
        store.open_turn_count(),
        1,
        "only one follow-up message turn opened while compact waits"
    );

    store.close_turn(1, "reply-after-compact-turn");
    for _ in 0..4 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    assert_eq!(
        compact_calls(&store),
        1,
        "queued compact then runs exactly once when turn slot is free"
    );
    assert_eq!(
        store.sent_log().len(),
        2,
        "/compact itself is never sent as a model message"
    );
}

#[gpui::test]
fn palette_compact_enter_while_busy_queues_instead_of_immediate_run(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let (view, vtc, store) = mount(cx, chat);

    submit_text(&view, vtc, "busy stream");
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/ c o m p");
    draw_now(vtc);
    vtc.cx.simulate_keystrokes(wh, "enter");
    for _ in 0..4 {
        vtc.run_until_parked();
        draw_now(vtc);
    }

    assert_eq!(
        compact_calls(&store),
        0,
        "palette Enter on /compact while busy must queue, not run immediately"
    );
    assert_eq!(view.read_with(vtc, |v, _| v.send_queue.len(cid)), 1);

    store.close_turn(0, "done");
    for _ in 0..4 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    assert_eq!(compact_calls(&store), 1);
    assert_eq!(store.sent_log(), vec![(cid, "busy stream".to_string())]);
}

#[gpui::test]
fn idle_compact_still_runs_once_without_sending_text_turn(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let (view, vtc, store) = mount(cx, chat);

    submit_text(&view, vtc, "/compact");
    for _ in 0..4 {
        vtc.run_until_parked();
        draw_now(vtc);
    }

    assert_eq!(
        compact_calls(&store),
        1,
        "idle /compact still runs promptly once"
    );
    assert!(
        store.sent_log().is_empty(),
        "idle /compact must not send /compact text to model"
    );
    assert!(view.read_with(vtc, |v, _| v.send_queue.is_empty(cid)));
    assert!(!view.read_with(vtc, |v, _| v.compact_in_flight));
}

#[gpui::test]
fn compact_error_pauses_remaining_queue_and_holds_followup_messages(cx: &mut TestAppContext) {
    let chat = sample_chat(1);
    let cid = chat.id();
    let (view, vtc, store) = mount(cx, chat);

    submit_text(&view, vtc, "active before compact");
    submit_text(&view, vtc, "/compact");
    submit_text(&view, vtc, "/compact");
    if let Ok(mut slot) = store.compact_error.lock() {
        *slot = Some("compact backend failed".to_string());
    }

    store.close_turn(0, "partial answer");
    for _ in 0..6 {
        vtc.run_until_parked();
        draw_now(vtc);
    }

    assert_eq!(compact_calls(&store), 1, "compact attempted once");
    assert_eq!(
        store.sent_log(),
        vec![(cid, "active before compact".to_string())],
        "command after failed compact must NOT auto-fire or be sent as text"
    );
    let remaining = view.read_with(vtc, |v, _| v.send_queue.items(cid));
    assert_eq!(
        remaining.len(),
        1,
        "one follow-up command stays visible in queue"
    );
    assert!(
        remaining[0].compact,
        "follow-up item is the second /compact command"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.mode(cid)),
        crate::send_queue::DrainMode::Paused,
        "failed compact must set DrainMode::Paused on the remaining queue"
    );
    assert!(!view.read_with(vtc, |v, _| v.compact_in_flight));
}
