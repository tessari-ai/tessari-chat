//! C16 GPUI tests: `control-enter` (`ctrl-enter` GPUI keystroke) keymap and real key event dispatch on composer.

use std::sync::Arc;

use gpui::{Entity, Focusable, TestAppContext, VisualTestContext};
use tessari_chat_types::ChatId;

use super::RootView;
use crate::app::{Message, NavSection};
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::test_store::sample_chat;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn mount(
    cx: &mut TestAppContext,
) -> (
    Entity<RootView>,
    &mut VisualTestContext,
    Arc<QueueWindowStore>,
    ChatId,
) {
    cx.update(|app| {
        gpui_component::init(app);
        crate::composer_keymap::init(app);
    });
    let chat = sample_chat(1);
    let cid = chat.id();
    let ws = QueueWindowStore::new(chat);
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

#[gpui::test]
fn control_enter_keymap_binds_secondary_input_action() {
    let cx = TestAppContext::single();
    cx.update(|app| {
        gpui_component::init(app);
        crate::composer_keymap::init(app);
    });
    assert_eq!(
        cx.update(|app| crate::composer_keymap::find_enter_binding_flags(app, "ctrl-enter")),
        Some((true, false)),
        "control-enter (`ctrl-enter` GPUI keystroke, modifiers.control) must map to Enter {{ secondary: true, shift: false }}"
    );
    let parsed = gpui::Keystroke::parse("ctrl-enter").expect("valid keystroke");
    assert!(
        parsed.modifiers.control && parsed.key == "enter",
        "control modifier on enter key"
    );
    assert_eq!(
        cx.update(|app| crate::composer_keymap::find_enter_binding_flags(app, "enter")),
        Some((false, false)),
        "plain enter binding unchanged (not secondary submit action)"
    );
    if cfg!(target_os = "macos") {
        assert_eq!(
            cx.update(|app| crate::composer_keymap::find_enter_binding_flags(app, "cmd-enter")),
            Some((true, false)),
            "cmd-enter binding unchanged on macOS"
        );
    }
}

#[gpui::test]
fn control_enter_simulated_keystrokes_submit_once_without_newline_and_preserve_cmd_enter(
    cx: &mut TestAppContext,
) {
    let (view, vtc, store, cid) = mount(cx);

    type_and_press(&view, vtc, "hello ctrl enter", "ctrl-enter");
    assert_eq!(
        store.sent_log(),
        vec![(cid, "hello ctrl enter".to_string())],
        "Ctrl+Enter must submit composer text exactly once through same send path"
    );
    assert_eq!(
        view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string()),
        "",
        "composer cleared after Ctrl+Enter send with no stray newline"
    );
    assert_eq!(view.read_with(vtc, |v, _| v.state.draft.clone()), "");

    store.close_turn(0, "r1");
    vtc.run_until_parked();

    if cfg!(target_os = "macos") {
        type_and_press(&view, vtc, "hello cmd enter", "cmd-enter");
        assert_eq!(
            store.sent_log().len(),
            2,
            "Cmd+Enter still submits after adding Ctrl+Enter"
        );
        assert_eq!(store.sent_log()[1], (cid, "hello cmd enter".to_string()));
        store.close_turn(1, "r2");
        vtc.run_until_parked();
    }

    let prev_sent = store.sent_log().len();
    type_and_press(&view, vtc, "plain enter line", "enter");
    assert_eq!(
        store.sent_log().len(),
        prev_sent,
        "plain Enter in multiline composer must NOT submit message"
    );
    let val_after_plain = view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string());
    assert!(
        val_after_plain.contains('\n'),
        "plain Enter still inserts newline in multiline composer: {val_after_plain:?}"
    );
}
