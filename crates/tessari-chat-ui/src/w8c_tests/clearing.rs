//! TDD tests for clear queue button (`queue_clear_all_button` filter).

use std::sync::Arc;

use gpui::{Modifiers, TestAppContext};

use crate::send_queue::{clear_queue_aria_label, SendQueue};
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::RootView;

#[test]
fn queue_clear_all_button_pure_clears_only_target_chat_and_ready_now_without_sends() {
    let mut q = SendQueue::new();
    let a = tessari_chat_types::ChatId::new();
    let b = tessari_chat_types::ChatId::new();
    q.enqueue(a, "a1".to_string(), Vec::new(), None);
    q.enqueue(a, "a2".to_string(), Vec::new(), None);
    q.enqueue_command(a, "/a3".to_string(), Vec::new());
    q.enqueue(b, "b1".to_string(), Vec::new(), None);
    q.enqueue(b, "b2".to_string(), Vec::new(), None);
    // Put one item into ready_now as well to verify held promoted item also cleared without send.
    let a3_id = q.items(a).last().map(|i| i.id).unwrap_or(0);
    let _ = q.send_now(a, a3_id, true);

    let removed = q.clear_all_for_chat(a);
    assert_eq!(
        removed, 3,
        "clears all 3 enqueued items including ready_now"
    );
    assert_eq!(q.len(a), 0, "chat A queue length N>0 -> 0 immediately");
    assert!(
        q.ready_now(a).is_none(),
        "ready_now also cleared, never fired"
    );
    assert_eq!(q.len(b), 2, "other chat B queue untouched");
    assert!(
        q.loss_accounting_holds(),
        "cleared items counted as deleted, loss holds"
    );
    assert!(
        clear_queue_aria_label().to_lowercase().contains("clear"),
        "accessible label mentions clear"
    );
}

#[gpui::test]
fn queue_clear_all_button_click_empties_popover_immediately_with_zero_dispatches(
    cx: &mut TestAppContext,
) {
    cx.update(gpui_component::init);
    let chat_a = sample_chat(1);
    let chat_b = sample_chat(1);
    let a_id = chat_a.id();
    let b_id = chat_b.id();
    let store = Arc::new(QueueWindowStore::new(chat_a.clone()));
    let in_view = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();

    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat_a, chat_b];
        v.state.current = Some(a_id);
        v.send_queue
            .enqueue(a_id, "queued A1".to_string(), Vec::new(), None);
        v.send_queue
            .enqueue(a_id, "queued A2".to_string(), Vec::new(), None);
        v.send_queue
            .enqueue_command(a_id, "/cmdA".to_string(), Vec::new());
        v.send_queue
            .enqueue(b_id, "queued B1".to_string(), Vec::new(), None);
        v.send_queue.set_collapsed(false);
        cx.notify();
    });
    vtc.run_until_parked();
    vtc.update(|window, cx| window.draw(cx).clear(cx));

    let btn = vtc
        .debug_bounds("queue-clear-all")
        .expect("Clear queue button must render in queue popover header");
    let sent_before = store.sent_log();
    vtc.simulate_click(btn.center(), Modifiers::default());
    vtc.run_until_parked();
    vtc.update(|window, cx| window.draw(cx).clear(cx));

    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.len(a_id)),
        0,
        "current chat queue empty after click"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.len(b_id)),
        1,
        "other chat B queue unchanged"
    );
    assert_eq!(
        store.sent_log(),
        sent_before,
        "0 model dispatches caused by clear click"
    );
    assert!(
        vtc.debug_bounds("send-queue-popover").is_none(),
        "queue card disappears/empty immediately after all cleared"
    );
    assert!(
        vtc.debug_bounds("queue-clear-all").is_none()
            || view.read_with(vtc, |v, _| v.send_queue.is_empty(a_id))
    );
}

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
