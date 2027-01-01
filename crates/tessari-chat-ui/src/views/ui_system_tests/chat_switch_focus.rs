//! Chat selection focus lock and message-search overlay alignment tests (`P1D-B`).

use std::sync::Arc;

use gpui::{px, size, Entity, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::ChatId;

use crate::app::{AppState, Message};
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn mk_chat(title: &str) -> Chat {
    let cid = ChatId::new();
    let now = std::time::SystemTime::now();
    let u = ChatMessage::new(
        tessari_chat_types::MessageId::new(),
        cid,
        Role::User,
        "sample prompt",
        now,
    )
    .expect("user msg");
    Chat::from_parts(cid, title.to_string(), now, now, vec![u], None, None)
}

fn mount_view(cx: &mut TestAppContext, chat: Chat) -> (Entity<RootView>, &mut VisualTestContext) {
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(900.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

#[test]
fn chat_switch_pure_explicit_select_beats_late_upserted() {
    let ca = mk_chat("Chat A");
    let cb = mk_chat("Chat B");
    let id_b = cb.id();

    let mut st = AppState::default();
    st.update(Message::ChatsLoaded(vec![ca.clone(), cb.clone()]));
    st.update(Message::SelectChat(id_b));
    assert_eq!(st.current, Some(id_b));

    st.update(Message::ChatUpserted(ca.clone()));
    assert_eq!(
        st.current,
        Some(id_b),
        "late ChatUpserted for A must not yank focus away from explicitly selected B"
    );
    assert_eq!(st.current_chat().map(Chat::id), Some(id_b));

    // Control arm: NewChat resets explicit lock so a fresh stream may select first chat.
    st.update(Message::NewChat);
    st.update(Message::ChatUpserted(ca.clone()));
    assert_eq!(st.current, Some(ca.id()));
}

#[gpui::test]
fn chat_switch_window_select_chat_survives_background_upserted(cx: &mut TestAppContext) {
    let chat_b = mk_chat("Chat B window");
    let id_b = chat_b.id();
    let chat_a = test_store::sample_chat(2);
    let (view, vtc) = mount_view(cx, chat_b);

    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat_a.clone(), v.state.chats[0].clone()];
        v.dispatch(Message::SelectChat(id_b), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(view.read_with(vtc, |v, _| v.state.current), Some(id_b));

    view.update(vtc, |v, cx| {
        v.dispatch(Message::ChatUpserted(chat_a), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(id_b),
        "window RootView selection must stay on B after ChatUpserted(A)"
    );
}

#[gpui::test]
fn chat_switch_search_overlay_input_button_summary_aligned(cx: &mut TestAppContext) {
    let chat = test_store::sample_chat(2);
    let (view, vtc) = mount_view(cx, chat);

    view.update(vtc, |v, cx| v.open_chat_msg_search(cx));
    vtc.run_until_parked();
    draw_now(vtc);

    let input_b = vtc
        .debug_bounds("chat-msg-search-input")
        .expect("search input bounds");
    let run_b = vtc
        .debug_bounds("chat-msg-search-run")
        .expect("search run bounds");
    let input_h = f32::from(input_b.size.height);
    let run_h = f32::from(run_b.size.height);
    assert!(
        (input_h - 36.0).abs() <= 1.5 && (run_h - 36.0).abs() <= 1.5,
        "search input and button must both be 36px tall, got {input_h} and {run_h}"
    );
    assert!(
        (f32::from(input_b.origin.y) - f32::from(run_b.origin.y)).abs() <= 1.5,
        "search input and run button must share top origin.y"
    );

    let scope_b = vtc
        .debug_bounds("chat-msg-search-scope")
        .expect("search scope bounds");
    let summary_b = vtc
        .debug_bounds("chat-msg-search-summary")
        .expect("search summary element must carry a debug selector");
    let gap = f32::from(summary_b.origin.x)
        - (f32::from(scope_b.origin.x) + f32::from(scope_b.size.width));
    assert!(
        gap >= 8.0,
        "summary must sit at least 8px to the right of scope pill, got gap {gap}"
    );
}
