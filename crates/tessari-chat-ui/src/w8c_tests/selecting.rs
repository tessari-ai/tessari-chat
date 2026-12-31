//! TDD tests for mouse text selection in chat (`chat_text_selection` filter).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use gpui::{px, AppContext as _, Entity, MouseButton, Point, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatMessage, Role};
use tessari_chat_types::MessageId;

use crate::selectable_text::bubble_click_toggles_collapse;
use crate::views::queue_window_store::QueueWindowStore;
use crate::views::RootView;

fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        let _ = window.draw(cx);
    });
}

fn chat_with_user_and_assistant_table() -> (
    Chat,
    tessari_chat_types::ChatId,
    tessari_chat_types::MessageId,
    tessari_chat_types::MessageId,
) {
    let cid = tessari_chat_types::ChatId::new();
    let now = std::time::SystemTime::now();
    let mk =
        |role: Role, s: &str| ChatMessage::new(MessageId::new(), cid, role, s, now).expect("msg");
    let u = mk(Role::User, "alpha user selectable text omega");
    let a = mk(Role::Assistant, "intro selectable segment words here\n\n| ColA | ColB |\n| --- | --- |\n| cellleft | cellright |\n");
    let uid = u.id();
    let aid = a.id();
    let chat = Chat::from_parts(
        cid,
        "sel chat".to_string(),
        now,
        now,
        vec![u, a],
        None,
        None,
    );
    (chat, cid, uid, aid)
}

fn mount_in_component_root(
    cx: &mut TestAppContext,
    chat: Chat,
) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(QueueWindowStore::new(chat.clone()));
    let view_slot: Rc<RefCell<Option<Entity<RootView>>>> = Rc::new(RefCell::new(None));
    let slot_in = view_slot.clone();
    let (_root, vtc) = cx.add_window_view(move |window, cx| {
        let view = cx.new(|cx| RootView::new(store, window, cx));
        *slot_in.borrow_mut() = Some(view.clone());
        gpui_component::Root::new(view, window, cx)
    });
    let view = view_slot.borrow().clone().expect("root view captured");
    vtc.run_until_parked();
    let cid_now = chat.id();
    view.update(vtc, |v, cx| {
        v.state.chats = vec![chat];
        v.state.current = Some(cid_now);
        cx.notify();
    });
    vtc.run_until_parked();
    vtc.update(|window, cx| {
        if window.focused(cx).is_none() {
            window.focus_next(cx);
        }
    });
    draw_now(vtc);
    (view, vtc)
}

fn drag_between(vtc: &mut VisualTestContext, from: Point<gpui::Pixels>, to: Point<gpui::Pixels>) {
    vtc.run_until_parked();
    draw_now(vtc);
    vtc.simulate_mouse_down(from, MouseButton::Left, gpui::Modifiers::default());
    vtc.simulate_mouse_move(to, Some(MouseButton::Left), gpui::Modifiers::default());
    vtc.simulate_mouse_up(to, MouseButton::Left, gpui::Modifiers::default());
    draw_now(vtc);
}

fn copy_via_platform_shortcut(vtc: &mut VisualTestContext) -> String {
    vtc.update(|window, cx| {
        if let Some(focus) = window.focused(cx) {
            focus.dispatch_action(&gpui_component::input::Copy, window, cx);
        }
    });
    vtc.run_until_parked();
    let clip = vtc.update(|_window, cx| {
        cx.read_from_clipboard()
            .and_then(|item| item.text())
            .unwrap_or_default()
    });
    if !clip.is_empty() {
        return clip;
    }
    let wh = vtc.update(|window, _| window.window_handle());
    let key = if cfg!(target_os = "macos") {
        "cmd-c"
    } else {
        "ctrl-c"
    };
    vtc.cx.simulate_keystrokes(wh, key);
    vtc.run_until_parked();
    vtc.update(|_window, cx| {
        cx.read_from_clipboard()
            .and_then(|item| item.text())
            .unwrap_or_default()
    })
}

#[test]
fn chat_text_selection_drag_distance_never_toggles_collapse_pure() {
    let p0 = Point {
        x: px(10.0),
        y: px(10.0),
    };
    let clean = Point {
        x: px(12.0),
        y: px(11.0),
    };
    let drag_x = Point {
        x: px(60.0),
        y: px(10.0),
    };
    let drag_y = Point {
        x: px(10.0),
        y: px(60.0),
    };
    assert!(
        bubble_click_toggles_collapse(p0, clean),
        "clean click still toggles collapse"
    );
    assert!(
        !bubble_click_toggles_collapse(p0, drag_x),
        "horizontal drag never toggles collapse"
    );
    assert!(
        !bubble_click_toggles_collapse(p0, drag_y),
        "vertical drag never toggles collapse"
    );
}

#[gpui::test]
fn chat_text_selection_user_assistant_and_table_cells_drag_select_copy_without_collapse(
    cx: &mut TestAppContext,
) {
    let (chat, cid, uid, aid) = chat_with_user_and_assistant_table();
    let (view, vtc) = mount_in_component_root(cx, chat);
    let _ = cid;

    // 1. User bubble text drag -> non-empty copy substring -> no collapse toggle.
    let ub = vtc
        .debug_bounds(sel(&format!("msg-bubble-{uid}")))
        .unwrap_or_else(|| panic!("user bubble bounds missing"));
    let u_start = Point {
        x: ub.origin.x + px(20.0),
        y: ub.origin.y + ub.size.height / 2.0,
    };
    let u_end = Point {
        x: ub.origin.x + px(300.0),
        y: ub.origin.y + ub.size.height / 2.0,
    };
    drag_between(vtc, u_start, u_end);
    let u_clip = copy_via_platform_shortcut(vtc);
    assert!(
        !u_clip.trim().is_empty(),
        "user bubble drag produces non-empty selection (clipboard={u_clip:?})"
    );
    let u_source = view.read_with(vtc, |v, _| {
        v.state
            .chats
            .iter()
            .flat_map(|c| c.messages().iter())
            .find(|m| m.id() == uid)
            .map(|m| m.content().to_string())
            .unwrap_or_default()
    });
    assert!(
        u_source.contains(u_clip.trim()),
        "copied user text is exact substring of source: {u_clip:?} in {u_source:?}"
    );
    assert!(
        !view.read_with(vtc, |v, _| v.state.collapsed_messages.contains(&uid)),
        "user bubble drag selection must NOT toggle collapse"
    );

    // 2. Table cell drag -> copy cell text substring -> no collapse toggle.
    let cell_sel = format!("md-table-row-{aid}-0-0");
    let cb = vtc
        .debug_bounds(sel(&cell_sel))
        .unwrap_or_else(|| panic!("table cell bounds missing for {cell_sel}"));
    let c_start = Point {
        x: cb.origin.x + px(16.0),
        y: cb.origin.y + cb.size.height / 2.0,
    };
    let c_end = Point {
        x: cb.origin.x + cb.size.width - px(13.0),
        y: cb.origin.y + cb.size.height / 2.0,
    };
    drag_between(vtc, c_start, c_end);
    let c_clip = copy_via_platform_shortcut(vtc);
    assert!(
        !c_clip.trim().is_empty(),
        "table cell drag produces non-empty selection (clipboard={c_clip:?})"
    );
    assert!(
        c_clip.contains("cellleft") || "cellleft".contains(c_clip.trim()),
        "cell selected text comes from cell content: {c_clip:?}"
    );
    assert!(
        !view.read_with(vtc, |v, _| v.state.collapsed_messages.contains(&aid)),
        "table cell drag must NOT toggle bubble collapse"
    );
}
