//! GPUI window tests for `Chat | Coding` placement/persistence and iOS master switch knob.

use std::sync::Arc;

use gpui::{point, px, size, Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::ChatMode;

use super::plugins_window_store::PluginsWindowStore;
use super::root::{ChatStore, RootView};
use super::strategy_window_store::StrategyWindowStore;
use crate::app::{Message, NavSection, SettingsScreen};
use crate::plugin_state::PluginOverviewData;
use crate::views::test_store;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn bounds_for(vtc: &mut VisualTestContext, selector: &str) -> gpui::Bounds<gpui::Pixels> {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"))
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let b = bounds_for(vtc, selector);
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
}

fn overlap_area(a: gpui::Bounds<gpui::Pixels>, b: gpui::Bounds<gpui::Pixels>) -> f32 {
    let ax0 = f32::from(a.origin.x);
    let ay0 = f32::from(a.origin.y);
    let ax1 = ax0 + f32::from(a.size.width);
    let ay1 = ay0 + f32::from(a.size.height);
    let bx0 = f32::from(b.origin.x);
    let by0 = f32::from(b.origin.y);
    let bx1 = bx0 + f32::from(b.size.width);
    let by1 = by0 + f32::from(b.size.height);
    let w = ax1.min(bx1) - ax0.max(bx0);
    let h = ay1.min(by1) - ay0.max(by0);
    if w > 0.0 && h > 0.0 {
        w * h
    } else {
        0.0
    }
}

fn mount_strategy_chat(
    cx: &mut TestAppContext,
    chats: Vec<tessari_chat_core::chats::Chat>,
    select_id: tessari_chat_types::ChatId,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    Arc<StrategyWindowStore>,
) {
    cx.update(gpui_component::init);
    let first = chats.first().expect("at least one chat").clone();
    let mut base = StrategyWindowStore::new(first, true, None, None);
    for c in chats.iter().skip(1) {
        base.inner.chats.push(c.clone());
    }
    let store = Arc::new(base);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Chats), cx);
        v.dispatch(Message::ChatsLoaded(chats.clone()), cx);
        v.dispatch(Message::SelectChat(select_id), cx);
    });
    vtc.simulate_resize(size(px(1200.0), px(850.0)));
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (view, vtc, store)
}

#[gpui::test]
fn chat_mode_switch_top_bar_persists_mode_and_keeps_current_attachments_draft(
    cx: &mut TestAppContext,
) {
    let mut chat_a = test_store::sample_chat(2);
    chat_a.set_title("Chat A").ok();
    let mut chat_b = test_store::sample_chat(2);
    chat_b.set_title("Chat B").ok();
    let id_a = chat_a.id();
    let id_b = chat_b.id();
    let (view, vtc, store) = mount_strategy_chat(cx, vec![chat_a, chat_b], id_a);
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(id_a),
        "initial current is chat A"
    );

    view.update(vtc, |v, _| {
        v.state.pending_attachments = vec!["/tmp/keep-me.png".to_string()];
        v.state.draft = "unsent draft text".to_string();
    });

    let sw = bounds_for(vtc, "chat-mode-switch");
    let left = bounds_for(vtc, "chat-mode-chat");
    let right = bounds_for(vtc, "chat-mode-coding");
    let msgs = bounds_for(vtc, "messages-scroll");
    assert!(
        f32::from(sw.origin.y) < f32::from(msgs.origin.y),
        "for a chat with messages the switch sits in the chat header above messages-scroll (switch y={:?}, msgs y={:?})",
        sw.origin.y,
        msgs.origin.y
    );
    assert_eq!(
        overlap_area(left, right),
        0.0,
        "left and right segments do not overlap"
    );

    click_selector(vtc, "chat-mode-coding");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.current),
        Some(id_a),
        "switching mode must never change current chat"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| {
            v.state
                .chats
                .iter()
                .find(|c| c.id() == id_a)
                .map(|c| c.chat_mode())
        }),
        Some(ChatMode::Coding),
        "chat A chat_mode flips to Coding"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v
            .state
            .chats
            .iter()
            .find(|c| c.id() == id_b)
            .map(|c| c.chat_mode())),
        Some(ChatMode::Chat),
        "chat B is untouched"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.pending_attachments.clone()),
        vec!["/tmp/keep-me.png".to_string()],
        "staged attachments preserved"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.draft.clone()),
        "unsent draft text",
        "composer draft preserved"
    );
    assert!(
        store
            .chat_mode_calls()
            .iter()
            .any(|(cid, m)| *cid == id_a && *m == ChatMode::Coding),
        "store set_chat_mode persisted Coding for chat A: {:?}",
        store.chat_mode_calls()
    );

    click_selector(vtc, "chat-mode-chat");
    assert_eq!(
        view.read_with(vtc, |v, _| {
            v.state
                .chats
                .iter()
                .find(|c| c.id() == id_a)
                .map(|c| c.chat_mode())
        }),
        Some(ChatMode::Chat),
        "clicking left segment switches back to Chat"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.pending_attachments.len()),
        1
    );
}

#[gpui::test]
fn chat_mode_switch_centered_for_empty_chat(cx: &mut TestAppContext) {
    let chat = test_store::sample_chat(0);
    let id = chat.id();
    let (_view, vtc, _store) = mount_strategy_chat(cx, vec![chat], id);

    let sw = bounds_for(vtc, "chat-mode-switch");
    let msgs = bounds_for(vtc, "messages-scroll");
    assert!(
        f32::from(sw.origin.y) >= f32::from(msgs.origin.y),
        "for an empty chat the switch sits inside the center message area below the top header (switch y={:?}, msgs y={:?})",
        sw.origin.y,
        msgs.origin.y
    );
}

#[gpui::test]
fn ios_master_switch_geometry_and_knob_position_track_state(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = test_store::sample_chat(2);
    let store = Arc::new(PluginsWindowStore::new(
        chat,
        PluginOverviewData {
            hooks_enabled: true,
            ..Default::default()
        },
    ));
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1400.0), px(1050.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Plugins), cx);
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    for expected_on in [true, false, true] {
        let track = bounds_for(vtc, "plugins-hooks-master-toggle");
        let knob = bounds_for(vtc, "plugins-hooks-master-toggle-knob");
        let tw: f32 = track.size.width.into();
        let th: f32 = track.size.height.into();
        assert!(
            (tw - 44.0).abs() < 0.01 && (th - 26.0).abs() < 0.01,
            "iOS switch track is 44x26 px (got {tw}x{th})"
        );
        let track_cx = f32::from(track.origin.x) + tw / 2.0;
        let knob_cx = f32::from(knob.origin.x) + f32::from(knob.size.width) / 2.0;
        assert_eq!(
            knob_cx > track_cx,
            expected_on,
            "knob sits on the {} side when state is {expected_on}",
            if expected_on { "right" } else { "left" }
        );
        click_selector(vtc, "plugins-hooks-master-toggle");
        assert_eq!(
            view.read_with(vtc, |v, _| v.plugins_hooks_enabled),
            !expected_on,
            "master switch click flips plugins_hooks_enabled"
        );
    }
}
