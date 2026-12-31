//! Queue continuation invariant tests: non-user stops/errors/compaction failures never strand queue.

use std::sync::Arc;

use super::send_queue::pauses_queue_after_turn_end;
use super::views::RootView;

fn sample_chat(message_count: usize) -> tessari_chat_core::chats::Chat {
    use std::time::SystemTime;
    let mut chat =
        tessari_chat_core::chats::Chat::new(tessari_chat_types::ChatId::new(), SystemTime::now());
    for i in 0..message_count {
        let m = tessari_chat_core::chats::ChatMessage::new(
            tessari_chat_types::MessageId::new(),
            chat.id(),
            tessari_chat_core::chats::Role::User,
            format!("seed-{i}"),
            SystemTime::now(),
        )
        .unwrap_or_else(|e| panic!("chat msg: {e}"));
        chat.append(m, SystemTime::now());
    }
    chat
}
use super::views::strategy_window_store::StrategyWindowStore;

#[test]
fn queue_nonhang_pure_pause_rule_only_explicit_user_stop() {
    assert!(
        !pauses_queue_after_turn_end(false),
        "non-user stop (hook checkpoint / stream error) must NOT pause queue"
    );
    assert!(
        pauses_queue_after_turn_end(true),
        "explicit human Stop button MUST still pause queue"
    );
}

#[gpui::test]
fn queue_nonhang_stream_error_advances_next_queued_item(cx: &mut gpui::TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(2);
    let chat_id = chat.id();
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    let store_in_view = store.clone();
    let (view, vtc) =
        cx.add_window_view(move |window, cx| RootView::new(store_in_view, window, cx));
    vtc.run_until_parked();

    let before_calls = *store.inner.stream_reply_count.lock().unwrap();
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat.clone()];
        v.state.current = Some(chat_id);
        v.active_turn_chat = Some(chat_id);
        v.send_queue.enqueue(
            chat_id,
            "queued-after-stream-error".to_string(),
            Vec::new(),
            None,
        );
        v.finish_turn_quiesced(0, chat_id, true, cx);
    });
    vtc.run_until_parked();

    let after_calls = *store.inner.stream_reply_count.lock().unwrap();
    let remaining = view.read_with(vtc, |v, _| v.send_queue.items(chat_id).len());
    assert_eq!(
        remaining, 0,
        "queued item must leave queue on non-user error stop"
    );
    assert!(
        after_calls > before_calls,
        "next queued turn must actually start on stream error"
    );
}

#[gpui::test]
fn queue_nonhang_failed_compact_advances_next_queued_item(cx: &mut gpui::TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(2);
    let chat_id = chat.id();
    let store = Arc::new(StrategyWindowStore::new(chat.clone(), false, None, None));
    if let Ok(mut g) = store.compact_reply.lock() {
        *g = Some(Err("simulated compact summary network failure".to_string()));
    }
    let store_in_view = store.clone();
    let (view, vtc) =
        cx.add_window_view(move |window, cx| RootView::new(store_in_view, window, cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat.clone()];
        v.state.current = Some(chat_id);
        v.send_queue.enqueue(
            chat_id,
            "queued-after-compact-failure".to_string(),
            Vec::new(),
            None,
        );
        v.run_compact_for_chat(chat_id, cx);
    });
    vtc.run_until_parked();

    let remaining = view.read_with(vtc, |v, _| v.send_queue.items(chat_id).len());
    let paused = view.read_with(vtc, |v, _| {
        matches!(
            v.send_queue.mode(chat_id),
            crate::send_queue::DrainMode::Paused
        )
    });
    assert!(!paused, "queue must not stay Paused after /compact failure");
    assert_eq!(
        remaining, 0,
        "queued item must run after /compact failure, not hang"
    );
}

use crate::send_queue::{queue_state_label, DrainMode};
use crate::views::queue_window_store::QueueWindowStore;

#[test]
fn queue_stall_stop_pause_holds_until_explicit_user_send_action() {
    let mut q = crate::send_queue::SendQueue::new();
    let chat = tessari_chat_types::ChatId::new();
    q.enqueue(chat, "msg-1".to_string(), Vec::new(), None);
    q.enqueue(chat, "msg-2".to_string(), Vec::new(), None);
    q.pause_for_stop(chat);

    assert_eq!(
        q.on_turn_quiesced(chat, true),
        None,
        "between Stop and user send action, paused queue must still hold"
    );
    q.resume_after_explicit_send(chat);
    assert_eq!(
        q.mode(chat),
        DrainMode::Auto,
        "explicit user send action must resume Auto drain (DrainMode::Paused contract)"
    );
    assert!(
        q.on_turn_quiesced(chat, true).is_some(),
        "normal completion after explicit resume launches next queued item"
    );
    assert!(q.loss_accounting_holds());
}

#[test]
fn queue_stall_pill_label_and_steered_removal_keep_state_honest() {
    assert_eq!(queue_state_label(5, DrainMode::Auto), "Queue: 5");
    assert_eq!(queue_state_label(5, DrainMode::Paused), "Queue: 5 (paused)");

    let mut q = crate::send_queue::SendQueue::new();
    let chat = tessari_chat_types::ChatId::new();
    q.enqueue(chat, "t1".to_string(), Vec::new(), None);
    q.enqueue_command(chat, "/c1".to_string(), Vec::new());
    q.enqueue(chat, "t2".to_string(), Vec::new(), None);
    let removed = q.remove_steered_texts(chat, &["t2".to_string()]);
    assert_eq!(removed, 1, "steered text removed once");
    assert_eq!(q.remove_steered_texts(chat, &["t2".to_string()]), 0);
    let items_now = q.items(chat);
    let left: Vec<&str> = items_now.iter().map(|it| it.display_text()).collect();
    assert_eq!(left, vec!["t1", "/c1"]);
    assert!(q.loss_accounting_holds());
}

fn mount_queue_store(
    cx: &mut gpui::TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut gpui::VisualTestContext,
    Arc<QueueWindowStore>,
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
    (view, vtc, store)
}

#[gpui::test]
fn queue_stall_explicit_composer_send_after_stop_unsticks_queue(cx: &mut gpui::TestAppContext) {
    let (view, vtc, store) = mount_queue_store(cx);
    let cid = view.read_with(vtc, |v, _| {
        v.state.current.unwrap_or_else(|| panic!("current chat"))
    });
    view.update(vtc, |v, cx| {
        v.send_queue
            .enqueue(cid, "first queued".to_string(), Vec::new(), None);
        v.send_queue
            .enqueue(cid, "second queued".to_string(), Vec::new(), None);
        v.send_queue.pause_for_stop(cid);
        cx.notify();
    });

    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value("manual resume", window, cx));
            v.dispatch(
                crate::app::Message::DraftChanged("manual resume".to_string()),
                cx,
            );
            v.send_draft(window, cx);
        });
    });
    vtc.run_until_parked();
    vtc.run_until_parked();
    let sent_after_manual: Vec<String> = store.sent_log().into_iter().map(|(_, t)| t).collect();
    assert_eq!(sent_after_manual, vec!["manual resume".to_string()]);

    store.close_turn(0, "manual reply done");
    vtc.run_until_parked();
    vtc.run_until_parked();

    let sent: Vec<String> = store.sent_log().into_iter().map(|(_, t)| t).collect();
    let remaining = view.read_with(vtc, |v, _| v.send_queue.len(cid));
    assert!(
        sent.contains(&"first queued".to_string()),
        "after explicit user send + normal turn end, queue must fire next item (sent={sent:?}, remaining={remaining})"
    );
    assert_eq!(remaining, 1, "one item dispatched, tail stays pending");
}

#[gpui::test]
fn queue_stall_stale_worker_quiescence_keeps_newer_turn_streaming(cx: &mut gpui::TestAppContext) {
    let (view, vtc, _store) = mount_queue_store(cx);
    let cid = view.read_with(vtc, |v, _| {
        v.state.current.unwrap_or_else(|| panic!("current chat"))
    });
    view.update(vtc, |v, cx| {
        v.begin_reply_for(Some(cid), "turn A".to_string(), Vec::new(), None, cx);
    });
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.send_queue
            .enqueue(cid, "queued during B".to_string(), Vec::new(), None);
        v.begin_reply_for(Some(cid), "turn B".to_string(), Vec::new(), None, cx);
    });
    vtc.run_until_parked();
    assert!(view.read_with(vtc, |v, _| v.state.streaming.is_some()));

    // Generation 0 predates both launched turns, so it is strictly older than current reply_gen.
    view.update(vtc, |v, cx| {
        v.finish_turn_quiesced(0, cid, false, cx);
    });
    vtc.run_until_parked();

    view.read_with(vtc, |v, _| {
        assert!(
            v.state.streaming.is_some(),
            "late close of stale worker A must NOT clear turn B's streaming state"
        );
        assert_eq!(v.active_turn_chat, Some(cid));
        assert_eq!(
            v.send_queue.len(cid),
            1,
            "stale worker close must not pop queue"
        );
    });
}
