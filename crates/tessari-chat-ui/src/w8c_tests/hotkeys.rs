//! TDD tests for send hotkey hint and immediate bypass send (`send_hotkey_hint_and_immediate_send`).

use std::sync::Arc;

use gpui::{Entity, Focusable, TestAppContext, VisualTestContext};

use crate::app::{Message, NavSection};
use crate::composer_keymap::{
    find_enter_binding_flags, find_immediate_send_binding, route_immediate_hotkey,
    send_hotkey_hint_text, SendRoute,
};
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| window.draw(cx).clear(cx));
}

fn mount(
    cx: &mut TestAppContext,
) -> (
    Entity<RootView>,
    &mut VisualTestContext,
    Arc<QueueWindowStore>,
    tessari_chat_types::ChatId,
) {
    cx.update(|app| {
        gpui_component::init(app);
        crate::composer_keymap::init(app);
    });
    let chat = sample_chat(1);
    let cid = chat.id();
    let store = Arc::new(QueueWindowStore::new(chat.clone()));
    let in_view = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    draw_now(vtc);
    (view, vtc, store, cid)
}

fn type_and_press(view: &Entity<RootView>, vtc: &mut VisualTestContext, text: &str, keys: &str) {
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value(text.to_string(), window, cx));
            v.dispatch(Message::DraftChanged(text.to_string()), cx);
        });
    });
    draw_now(vtc);
    let wh = vtc.update(|window, _| window.window_handle());
    vtc.cx.simulate_keystrokes(wh, keys);
    vtc.run_until_parked();
    draw_now(vtc);
}

#[test]
fn send_hotkey_hint_and_immediate_send_hint_text_lists_all_shortcuts() {
    let h = send_hotkey_hint_text();
    assert!(!h.trim().is_empty());
    for needle in [
        "Enter",
        "Ctrl+Enter",
        "Cmd+Enter",
        "Shift+Ctrl+Enter",
        "Shift+Cmd+Enter",
    ] {
        assert!(h.contains(needle), "hint text must list {needle}: {h}");
    }
}

#[test]
fn send_hotkey_hint_and_immediate_send_keymap_binds_shift_ctrl_and_shift_cmd_and_keeps_old() {
    let cx = TestAppContext::single();
    cx.update(|app| {
        gpui_component::init(app);
        crate::composer_keymap::init(app);
    });
    assert!(
        cx.update(|app| find_immediate_send_binding(app, "shift-ctrl-enter")),
        "shift-ctrl-enter must bind ImmediateSend"
    );
    assert!(
        cx.update(|app| find_immediate_send_binding(app, "shift-cmd-enter")),
        "shift-cmd-enter must bind ImmediateSend"
    );
    assert_eq!(
        cx.update(|app| find_enter_binding_flags(app, "ctrl-enter")),
        Some((true, false)),
        "existing ctrl-enter binding unchanged"
    );
    assert_eq!(
        route_immediate_hotkey(true, true),
        SendRoute::ImmediateBypassQueue
    );
    assert_eq!(
        route_immediate_hotkey(false, true),
        SendRoute::DefaultSendOrNewline
    );
}

#[gpui::test]
fn send_hotkey_hint_and_immediate_send_hint_label_renders_in_composer(cx: &mut TestAppContext) {
    let (_view, vtc, _store, _cid) = mount(cx);
    assert!(
        vtc.debug_bounds("composer-send-hint").is_some(),
        "visible send hotkey hint label rendered in composer"
    );
}

#[gpui::test]
fn send_hotkey_hint_and_immediate_send_idle_hotkey_starts_turn_without_queue_insert(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store, cid) = mount(cx);
    view.update(vtc, |v, cx| {
        v.send_queue
            .enqueue(cid, "pre-q1".to_string(), Vec::new(), None);
        v.send_queue
            .enqueue(cid, "pre-q2".to_string(), Vec::new(), None);
        cx.notify();
    });
    let enq_before = view.read_with(vtc, |v, _| v.send_queue.enqueued_total());

    type_and_press(&view, vtc, "immediate idle text", "shift-ctrl-enter");

    assert_eq!(
        store.sent_log(),
        vec![(cid, "immediate idle text".to_string())],
        "idle Shift+Ctrl+Enter starts immediate turn"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .send_queue
            .items(cid)
            .iter()
            .map(|i| i.display_text().to_string())
            .collect::<Vec<_>>()),
        vec!["pre-q1".to_string(), "pre-q2".to_string()],
        "pre-existing queue items untouched"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.enqueued_total()),
        enq_before,
        "0 queue inserts for immediate message"
    );
    assert_eq!(
        view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string()),
        "",
        "composer cleared after immediate send"
    );
}

#[gpui::test]
fn send_hotkey_hint_and_immediate_send_busy_hotkey_bypasses_queue_preserves_existing(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store, cid) = mount(cx);
    view.update(vtc, |v, cx| {
        v.begin_reply_for(Some(cid), "running turn".to_string(), Vec::new(), None, cx);
    });
    vtc.run_until_parked();
    assert_eq!(store.sent_log().len(), 1);

    view.update(vtc, |v, cx| {
        v.send_queue
            .enqueue(cid, "pre-q1".to_string(), Vec::new(), None);
        v.send_queue
            .enqueue(cid, "pre-q2".to_string(), Vec::new(), None);
        cx.notify();
    });
    let enq_before = view.read_with(vtc, |v, _| v.send_queue.enqueued_total());

    type_and_press(&view, vtc, "urgent bypass", "shift-cmd-enter");
    vtc.run_until_parked();
    vtc.run_until_parked();

    let texts: Vec<String> = store.sent_log().into_iter().map(|(_, t)| t).collect();
    assert_eq!(texts, vec!["running turn".to_string(), "urgent bypass".to_string()], "busy immediate hotkey dispatches message right after cancelled turn without queueing: {texts:?}");
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .send_queue
            .items(cid)
            .iter()
            .map(|i| i.display_text().to_string())
            .collect::<Vec<_>>()),
        vec!["pre-q1".to_string(), "pre-q2".to_string()],
        "pre-existing queue items preserved unchanged"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.enqueued_total()),
        enq_before,
        "0 queue inserts from busy immediate send"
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
