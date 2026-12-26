//! Headless GPUI window regression tests for W-CHATFIX: real `RootView` mounted
//! with a fake store, driven by simulated keyboard and wheel events through GPUI.

use gpui::{
    point, px, Focusable, PlatformInput, Point, ScrollDelta, ScrollEvent, TestAppContext,
    TouchPhase, VisualTestContext,
};

use super::*;
use crate::views::test_store::{sample_chat, sample_skills, FakeStore};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn wheel_at(pos: Point<gpui::Pixels>, delta_y: f32) -> PlatformInput {
    PlatformInput::Scroll(ScrollEvent {
        position: pos,
        delta: ScrollDelta::Pixels(point(px(0.0), px(delta_y))),
        modifiers: Default::default(),
        touch_phase: TouchPhase::Moved,
        source: gpui::ScrollSource::Pointer,
    })
}

fn mount(
    cx: &mut TestAppContext,
    chat: tessari_chat_core::chats::Chat,
    skills: Vec<crate::SkillItem>,
) -> (Entity<RootView>, &mut VisualTestContext, Arc<FakeStore>) {
    let chat_id = chat.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, skills));
    let store_in_view = store.clone();
    let (view, vtc) =
        cx.add_window_view(move |window, cx| RootView::new(store_in_view, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.state.current = Some(chat_id);
        cx.notify();
    });
    draw_now(vtc);
    draw_now(vtc);
    (view, vtc, store)
}

fn composer_focused(view: &Entity<RootView>, vtc: &mut VisualTestContext) -> bool {
    vtc.update(|window, cx| view.read(cx).composer.focus_handle(cx).is_focused(window))
}

fn search_focused(view: &Entity<RootView>, vtc: &mut VisualTestContext) -> bool {
    vtc.update(|window, cx| {
        view.read(cx)
            .palette_search
            .focus_handle(cx)
            .is_focused(window)
    })
}

fn window_handle(vtc: &mut VisualTestContext) -> gpui::AnyWindowHandle {
    vtc.update(|window, _cx| window.window_handle())
}

#[gpui::test]
fn chat_scroll_container_is_bounded_and_wheel_and_jump_work(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(30);
    let (view, vtc, _store) = mount(cx, chat, Vec::new());
    let max0 = view.read_with(vtc, |v, _| v.messages_scroll.max_offset().y);
    assert!(
        max0 > px(0.0),
        "messages-scroll must be bounded by its flex slot (max_offset.y was {max0:?})"
    );
    let off0 = view.read_with(vtc, |v, _| v.messages_scroll.offset().y);
    for _ in 0..6 {
        vtc.update(|window, cx| {
            window.dispatch_event(wheel_at(point(px(500.0), px(250.0)), 60.0), cx);
        });
        draw_now(vtc);
    }
    let (off_after, stick_after) = view.read_with(vtc, |v, _| {
        (v.messages_scroll.offset().y, v.stick_to_bottom)
    });
    assert!(
        off_after > off0,
        "wheel up must move scroll offset (before {off0:?}, after {off_after:?})"
    );
    assert!(
        !stick_after,
        "scrolling away from bottom must unpin stick_to_bottom"
    );

    view.update(vtc, |v, cx| v.jump_to_bottom(cx));
    draw_now(vtc);
    let (off_jump, stick_jump) = view.read_with(vtc, |v, _| {
        (v.messages_scroll.offset().y, v.stick_to_bottom)
    });
    let max_jump = view.read_with(vtc, |v, _| v.messages_scroll.max_offset().y);
    let gap = (max_jump + off_jump).max(px(0.0));
    assert!(stick_jump, "jump_to_bottom must re-enable stick_to_bottom");
    assert!(
        gap <= px(24.0),
        "jump_to_bottom must land at bottom, gap={gap:?}"
    );
}

#[gpui::test]
fn slash_palette_captures_typing_and_arrows_inside_popup(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(1);
    let (view, vtc, _store) = mount(cx, chat, sample_skills());
    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    draw_now(vtc);

    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/");
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.palette_open),
        "typing '/' in composer must open the slash palette"
    );
    assert!(
        search_focused(&view, vtc),
        "popup search input must own keyboard focus when palette opens"
    );
    vtc.cx.simulate_keystrokes(wh, "down");
    draw_now(vtc);
    assert_eq!(view.read_with(vtc, |v, _| v.palette_index), 1);
    vtc.cx.simulate_keystrokes(wh, "up up");
    draw_now(vtc);
    let expected_last = crate::commands::BUILTIN_COMMANDS.len() + sample_skills().len() - 1;
    assert_eq!(
        view.read_with(vtc, |v, _| v.palette_index),
        expected_last,
        "Up from top wraps to last palette row without reaching chat"
    );
    assert!(search_focused(&view, vtc), "arrows keep focus inside popup");

    vtc.cx.simulate_keystrokes(wh, "r u");
    draw_now(vtc);
    let (search_val, composer_val) = view.read_with(vtc, |v, cx| {
        (
            v.palette_search.read(cx).value().to_string(),
            v.composer.read(cx).value().to_string(),
        )
    });
    assert_eq!(search_val, "ru", "typed letters filter inside popup search");
    assert_eq!(
        composer_val, "",
        "typed letters after '/' must not leak into chat composer"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.palette_index),
        0,
        "changing search query resets highlight to first match"
    );
}

#[gpui::test]
fn slash_palette_tab_inserts_command_and_focuses_composer(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(1);
    let (view, vtc, _store) = mount(cx, chat, sample_skills());
    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    draw_now(vtc);

    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/ c o m p");
    draw_now(vtc);
    assert!(view.read_with(vtc, |v, _| v.palette_open));
    vtc.cx.simulate_keystrokes(wh, "tab");
    draw_now(vtc);

    assert!(
        !view.read_with(vtc, |v, _| v.palette_open),
        "Tab closes palette popup"
    );
    assert_eq!(
        view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string()),
        "/compact ",
        "Tab inserts highlighted command with trailing space for extra args"
    );
    assert!(
        composer_focused(&view, vtc),
        "Tab returns keyboard focus to chat composer for typing extra args"
    );
}

#[gpui::test]
fn slash_palette_escape_closes_and_allows_fresh_reopen(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(1);
    let (view, vtc, _store) = mount(cx, chat, sample_skills());
    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    draw_now(vtc);

    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/ r");
    draw_now(vtc);
    assert!(view.read_with(vtc, |v, _| v.palette_open));

    vtc.cx.simulate_keystrokes(wh, "escape");
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.palette_open),
        "Esc closes palette"
    );
    assert!(
        composer_focused(&view, vtc),
        "Esc restores focus to composer"
    );
    assert_eq!(
        view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string()),
        "",
        "popup search text does not stay in chat draft on Esc"
    );

    vtc.cx.simulate_keystrokes(wh, "/");
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.palette_open),
        "fresh '/' after Esc opens palette again"
    );
}

#[gpui::test]
fn slash_palette_enter_runs_selected_skill_immediately(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(1);
    let (view, vtc, store) = mount(cx, chat, sample_skills());
    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    draw_now(vtc);

    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/ r u s t");
    draw_now(vtc);
    assert!(view.read_with(vtc, |v, _| v.palette_open));
    vtc.cx.simulate_keystrokes(wh, "enter");
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        !view.read_with(vtc, |v, _| v.palette_open),
        "Enter closes palette"
    );
    let injected = store
        .injected_skills
        .lock()
        .map(|list| list.clone())
        .unwrap_or_default();
    assert_eq!(
        injected,
        vec!["rust-dev".to_string()],
        "Enter on /rust-dev must execute skill load (inject_skill) immediately"
    );
    assert_eq!(
        view.read_with(vtc, |v, cx| v.composer.read(cx).value().to_string()),
        "",
        "composer cleared after command execution"
    );
}

#[gpui::test]
fn slash_palette_enter_runs_compact_via_store(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(1);
    let chat_id = chat.id();
    let (view, vtc, store) = mount(cx, chat, sample_skills());
    assert_eq!(view.read_with(vtc, |v, _| v.state.current), Some(chat_id));
    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| composer_fh.focus(window, cx));
    draw_now(vtc);

    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/ c o m p");
    draw_now(vtc);
    vtc.cx.simulate_keystrokes(wh, "enter");
    vtc.run_until_parked();
    draw_now(vtc);

    let calls = store.compact_calls.lock().map(|c| c.len()).unwrap_or(0);
    assert_eq!(
        calls, 1,
        "Enter on /compact must run compact_chat exactly once"
    );
    assert!(!view.read_with(vtc, |v, _| v.palette_open));
}

#[gpui::test]
fn attachment_only_draft_with_empty_text_sends_stream_reply(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(1);
    let (view, vtc, store) = mount(cx, chat, Vec::new());
    let before = store.stream_reply_count.lock().map(|n| *n).unwrap_or(0);

    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.state.draft_attachments = vec!["/tmp/pic.png".to_string()];
            v.composer
                .update(cx, |i, cx| i.set_value(String::new(), window, cx));
            v.dispatch(Message::DraftChanged(String::new()), cx);
            v.send_draft(window, cx);
        });
    });
    vtc.run_until_parked();

    let after = store.stream_reply_count.lock().map(|n| *n).unwrap_or(0);
    assert_eq!(
        after,
        before.saturating_add(1),
        "attachment-only draft with empty text must still start a reply"
    );
}
