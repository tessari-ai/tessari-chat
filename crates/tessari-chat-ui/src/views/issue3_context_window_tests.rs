//! ISSUE-20261226-3 W9 GPUI window tests: cloud EngineLabel refreshes context window
//! and top bar context occupancy matches latest prompt (not cumulative multi-round output).

use std::sync::Arc;
use std::time::SystemTime;

use gpui::{TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::{ChatId, MessageId};

use super::RootView;
use crate::app::Message;
use crate::views::test_store::FakeStore;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sample_chat(chat: &str) -> (Chat, ChatId) {
    let now = SystemTime::now();
    let id = ChatId::new();
    let msg = ChatMessage::new(MessageId::new(), id, Role::User, chat.to_string(), now)
        .unwrap_or_else(|e| panic!("chat message: {e}"));
    let c = Chat::from_parts(id, chat.to_string(), now, now, vec![msg], None, None);
    (c, id)
}

#[test]
fn issue3_engine_label_triggers_context_window_refresh_from_store() {
    let (chat, id) = sample_chat("cloud ctx refresh");
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    let mut cx = TestAppContext::single();
    cx.update(gpui_component::init);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    draw_now(vtc);

    // FakeStore::context_window() returns None; pre-seed a stale window and check
    // that EngineLabel (dispatched on cloud_connect and connect_remote_engine
    // success) triggers a real store refresh that replaces the stale value.
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(crate::app::NavSection::Chats), cx);
        v.dispatch(Message::SelectChat(id), cx);
        v.state.current = Some(id);
        v.state.context_window = Some(4096);
        cx.notify();
    });
    draw_now(vtc);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.context_window),
        Some(4096),
        "stale window seeded before EngineLabel"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::EngineLabel("Kimi (Subscription / Kimi Code) / k3.2-flash".to_string()),
            cx,
        );
    });
    for _ in 0..3 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.context_window),
        None,
        "EngineLabel after engine connect must refresh context_window from store.context_window()"
    );
}

#[test]
fn issue3_top_bar_occupancy_matches_latest_prompt_and_cloud_meter_shows() {
    let (chat, id) = sample_chat("cloud occupancy");
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    let mut cx = TestAppContext::single();
    cx.update(gpui_component::init);
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1200.0), gpui::px(900.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(crate::app::NavSection::Chats), cx);
        v.dispatch(Message::SelectChat(id), cx);
        v.state.current = Some(id);
        v.dispatch(Message::ContextWindow(Some(1_000_000)), cx);
        v.dispatch(Message::ReplyStarted, cx);
        // Round 1 produced 40K completion tokens; round 2 input prompt is now 100K
        // (already includes round 1 outputs in context!). Cumulative reply.tokens = 45K.
        v.dispatch(
            Message::ReplyUsage {
                prompt_tokens: 50_000,
                completion_tokens: 40_000,
                reasoning_tokens: 35_000,
            },
            cx,
        );
        v.dispatch(
            Message::ReplyUsage {
                prompt_tokens: 100_000,
                completion_tokens: 5_000,
                reasoning_tokens: 4_000,
            },
            cx,
        );
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("live-context-meter").is_some(),
        "bottom live-context-meter renders for cloud context window while streaming"
    );
    assert!(
        vtc.debug_bounds("top-bar-context-meter").is_none(),
        "top-bar context meter removed per operator directive (context lives above composer)"
    );
    let fill_w = vtc
        .debug_bounds("live-context-bar-fill")
        .map(|fill| f32::from(fill.size.width));
    assert_eq!(
        fill_w.map(|w| (w - 9.6).abs() < 1.0),
        Some(true),
        "in-chat occupancy bar fill must reflect latest prompt 100K/1M (~9.6px within GPUI pixel-snap tolerance; buggy cumulative 145K would be ~13.9px), got {fill_w:?}"
    );
}
