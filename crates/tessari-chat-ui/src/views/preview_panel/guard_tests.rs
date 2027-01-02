//! Guard window tests for auto-open, background-chat safety, Escape/nav/modals, narrow width.

use gpui::{px, size, Focusable, TestAppContext};
use tessari_chat_types::ChatId;

use super::support::{
    bounds_opt, click_selector, draw_now, mount_preview, require_bounds, width_of,
};
use crate::app::{Message, NavSection};

#[gpui::test]
fn present_html_completion_auto_opens_preview_for_foreground_chat_only(cx: &mut TestAppContext) {
    let scripted = "http://127.0.0.1:49152/abc123/index.html";
    let (view, vtc) = mount_preview(cx, Some(scripted));

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::ReplyToolFinished {
                name: "present".to_string(),
                output: "Presented /tmp/notes.txt".to_string(),
                failed: false,
            },
            cx,
        );
        v.dispatch(
            Message::ReplyToolFinished {
                name: "present".to_string(),
                output: "Presented /tmp/game/index.html".to_string(),
                failed: true,
            },
            cx,
        );
        v.dispatch(
            Message::ReplyToolFinished {
                name: "write".to_string(),
                output: "Presented /tmp/game/index.html".to_string(),
                failed: false,
            },
            cx,
        );
    });
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.preview_open),
        "non-html, failed or non-present tools never auto-open preview"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::ReplyToolFinished {
                name: "present".to_string(),
                output: "Presented /tmp/game/index.html\nPresented /tmp/game/readme.md".to_string(),
                failed: false,
            },
            cx,
        );
    });
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.preview_open),
        "successful present of .html in foreground chat auto-opens preview panel"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.preview_url.clone()).as_deref(),
        Some(scripted)
    );
    assert!(bounds_opt(vtc, "preview-panel").is_some());

    vtc.update(|window, cx| {
        view.update(cx, |v, cx| v.close_preview(window, cx));
    });
    draw_now(vtc);
    assert!(!view.read_with(vtc, |v, _| v.preview_open));

    view.update(vtc, |v, cx| {
        v.active_turn_chat = Some(ChatId::new());
        v.dispatch(
            Message::ReplyToolFinished {
                name: "present".to_string(),
                output: "Presented /tmp/bg/game.html".to_string(),
                failed: false,
            },
            cx,
        );
    });
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    assert!(
        !view.read_with(vtc, |v, _| v.preview_open),
        "background chat present never pops open preview over current chat"
    );

    view.update(vtc, |v, cx| {
        v.active_turn_chat = None;
        v.dispatch(
            Message::ReplyToolFinished {
                name: "present".to_string(),
                output: "Presented /tmp/fg/game.html".to_string(),
                failed: false,
            },
            cx,
        );
    });
    for _ in 0..6 {
        vtc.run_until_parked();
    }
    assert!(view.read_with(vtc, |v, _| v.preview_open));
}

#[gpui::test]
fn preview_closes_on_escape_hides_on_non_chats_nav_and_tracks_modal_overlays(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_preview(cx, None);
    click_selector(vtc, "preview-panel-toggle-btn");
    assert!(view.read_with(vtc, |v, _| v.preview_open));

    let wh = vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            let fh = v.composer.focus_handle(cx);
            fh.focus(window, cx);
        });
        window.window_handle()
    });
    vtc.cx.simulate_keystrokes(wh, "escape");
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.preview_open),
        "Escape closes panel"
    );
    assert!(bounds_opt(vtc, "preview-panel").is_none());

    click_selector(vtc, "preview-panel-toggle-btn");
    assert!(view.read_with(vtc, |v, _| v.preview_open));

    view.update(vtc, |v, cx| {
        assert!(!v.preview_overlay_open(), "no overlay initially");
        v.palette_open = true;
        assert!(
            v.preview_overlay_open(),
            "command palette hides native view"
        );
        v.palette_open = false;
        v.state.tasks_popover_open = true;
        assert!(v.preview_overlay_open(), "tasks popover hides native view");
        v.state.tasks_popover_open = false;
        v.state.show_downloads = true;
        assert!(
            v.preview_overlay_open(),
            "downloads window hides native view"
        );
        v.state.show_downloads = false;
        v.chat_msg_search_open = true;
        assert!(v.preview_overlay_open(), "message search hides native view");
        v.chat_msg_search_open = false;
        assert!(!v.preview_overlay_open(), "overlays cleared");
        v.dispatch(Message::Nav(NavSection::Settings), cx);
    });
    draw_now(vtc);
    assert!(
        bounds_opt(vtc, "preview-panel").is_some(),
        "leaving Chats keeps right panel mounted on Settings per C03"
    );

    view.update(vtc, |v, cx| v.dispatch(Message::Nav(NavSection::Chats), cx));
    draw_now(vtc);
    assert!(
        bounds_opt(vtc, "preview-panel").is_some(),
        "return to Chats restores panel"
    );
}

#[gpui::test]
fn preview_push_width_keeps_chat_usable_on_narrow_800px_window(cx: &mut TestAppContext) {
    let (_view, vtc) = mount_preview(cx, None);
    vtc.update(|window, _cx| {
        window.resize(size(px(800.0), px(700.0)));
    });
    draw_now(vtc);
    click_selector(vtc, "preview-panel-toggle-btn");

    let panel = require_bounds(vtc, "preview-panel");
    let center = require_bounds(vtc, "chat-center-column");
    let panel_w = width_of(panel);
    let center_w = width_of(center);
    assert!(
        panel_w <= 480.5,
        "panel <= 60% of 800px viewport, got {panel_w}"
    );
    assert!(
        center_w >= 239.0,
        "chat keeps >=240px on 800px window, got {center_w}"
    );
    let center_right = f32::from(center.origin.x) + f32::from(center.size.width);
    assert!(center_right <= f32::from(panel.origin.x) + 1.0);
}
