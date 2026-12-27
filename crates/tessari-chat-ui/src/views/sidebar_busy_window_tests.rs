//! GPUI window tests for the sidebar working-chat two-color dot.

use std::sync::Arc;

use gpui::{px, size, TestAppContext, VisualTestContext};

use super::RootView;
use crate::app::{Message, NavSection};
use crate::views::test_store::{sample_chat, FakeStore};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn has_bounds(vtc: &mut VisualTestContext, selector: String) -> bool {
    vtc.debug_bounds(Box::leak(selector.into_boxed_str()))
        .is_some()
}

#[test]
fn test_sidebar_busy_dot_tracks_only_active_turn_chat_and_clears_when_idle() {
    // Arrange
    let mut cx = TestAppContext::single();
    cx.update(gpui_component::init);
    let chat_a = sample_chat(1);
    let chat_b = sample_chat(1);
    let id_a = chat_a.id();
    let id_b = chat_b.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat_a.clone(), Vec::new()));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1400.0), px(900.0)));
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat_a, chat_b];
        v.dispatch(Message::Nav(NavSection::Chats), cx);
        v.active_turn_chat = Some(id_a);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);

    // Act & Assert: only A has the working dot; row selectors stay intact.
    assert!(
        has_bounds(vtc, format!("chat-busy-{id_a}")),
        "working chat A must show busy dot"
    );
    assert!(
        !has_bounds(vtc, format!("chat-busy-{id_b}")),
        "idle chat B must not show busy dot"
    );
    assert!(has_bounds(vtc, format!("chat-age-{id_a}")));
    assert!(has_bounds(vtc, format!("chat-rename-{id_a}")));
    assert!(has_bounds(vtc, format!("chat-del-{id_a}")));

    // Act: switch active turn to chat B.
    view.update(vtc, |v, cx| {
        v.active_turn_chat = Some(id_b);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);

    // Assert: dot follows active turn to B only.
    assert!(!has_bounds(vtc, format!("chat-busy-{id_a}")));
    assert!(has_bounds(vtc, format!("chat-busy-{id_b}")));

    // Act: turn finishes.
    view.update(vtc, |v, cx| {
        v.active_turn_chat = None;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);

    // Assert: no busy dot anywhere once idle.
    assert!(!has_bounds(vtc, format!("chat-busy-{id_a}")));
    assert!(!has_bounds(vtc, format!("chat-busy-{id_b}")));

    // Reduced motion: busy chat shows static dot (no animated selector); restoring motion brings animation back.
    view.update(vtc, |v, cx| {
        v.active_turn_chat = Some(id_a);
        cx.notify();
    });
    vtc.cx.update(|app| app.set_reduce_motion(true));
    draw_now(vtc);
    draw_now(vtc);
    assert!(has_bounds(vtc, format!("chat-busy-static-{id_a}")));
    assert!(!has_bounds(vtc, format!("chat-busy-{id_a}")));

    vtc.cx.update(|app| app.set_reduce_motion(false));
    draw_now(vtc);
    draw_now(vtc);
    assert!(has_bounds(vtc, format!("chat-busy-{id_a}")));
    assert!(!has_bounds(vtc, format!("chat-busy-static-{id_a}")));
}

#[test]
fn test_sidebar_busy_dot_element_respects_reduced_motion_branch() {
    // Arrange
    let theme = crate::theme::Theme::dark();
    let id = tessari_chat_types::ChatId::new();

    // Act & Assert
    assert!(super::sidebar_busy::sidebar_busy_dot_element(true, true, id, &theme).is_some());
    assert!(super::sidebar_busy::sidebar_busy_dot_element(false, true, id, &theme).is_none());
    assert!(super::sidebar_busy::sidebar_busy_dot_element(true, false, id, &theme).is_some());
}
