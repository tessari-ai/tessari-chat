//! Headless `RootView` window tests for adjacent chat hover popover.

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use gpui::{point, px, size, Bounds, Modifiers, Pixels, TestAppContext, VisualTestContext};
use tessari_chat_core::chats::{Chat, ChatProject};
use tessari_chat_types::{ChatId, ProjectId};

use crate::app::{Message, NavSection};
use crate::views::test_store::FakeStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sel_s(text: &str) -> &'static str {
    Box::leak(text.to_string().into_boxed_str())
}

fn bounds_of(vtc: &mut VisualTestContext, selector: &str) -> Bounds<Pixels> {
    vtc.debug_bounds(sel_s(selector))
        .unwrap_or_else(|| panic!("expected debug selector {selector} rendered"))
}

fn overlap_area(a: Bounds<Pixels>, b: Bounds<Pixels>) -> f32 {
    let left = if a.origin.x > b.origin.x {
        a.origin.x
    } else {
        b.origin.x
    };
    let right_a = a.origin.x + a.size.width;
    let right_b = b.origin.x + b.size.width;
    let right = if right_a < right_b { right_a } else { right_b };
    let top = if a.origin.y > b.origin.y {
        a.origin.y
    } else {
        b.origin.y
    };
    let bot_a = a.origin.y + a.size.height;
    let bot_b = b.origin.y + b.size.height;
    let bot = if bot_a < bot_b { bot_a } else { bot_b };
    if right <= left || bot <= top {
        0.0
    } else {
        f32::from(right - left) * f32::from(bot - top)
    }
}

fn mount_popover_fixture(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    Chat,
    Chat,
    ChatProject,
) {
    cx.update(gpui_component::init);
    let now = SystemTime::now();
    let pid = ProjectId::new();
    let project = ChatProject::new(pid, "Alpha Project", now);
    let mut c1 = Chat::from_parts(
        ChatId::new(),
        "Architecture design for sidebar popover placement and overflow scrolling review"
            .to_string(),
        now,
        now,
        Vec::new(),
        Some(pid),
        Some("/work/alpha-project".to_string()),
    );
    let _ = &mut c1;
    let c2 = Chat::from_parts(
        ChatId::new(),
        "Second short chat".to_string(),
        now - Duration::from_secs(7_200),
        now - Duration::from_secs(7_200),
        Vec::new(),
        Some(pid),
        None,
    );
    let store = Arc::new(FakeStore {
        chats: vec![c1.clone(), c2.clone()],
        ..Default::default()
    });
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Chats), cx);
        v.dispatch(Message::ProjectsLoaded(vec![project.clone()]), cx);
        v.dispatch(Message::ChatsLoaded(vec![c1.clone(), c2.clone()]), cx);
    });
    vtc.simulate_resize(size(px(1280.0), px(1000.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, c1, c2, project)
}

fn move_mouse(vtc: &mut VisualTestContext, pos: gpui::Point<Pixels>) {
    vtc.simulate_mouse_move(pos, None::<gpui::MouseButton>, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn advance_ms(vtc: &mut VisualTestContext, ms: u64) {
    let executor = vtc.update(|_window, app_cx| app_cx.background_executor().clone());
    executor.advance_clock(Duration::from_millis(ms));
    vtc.run_until_parked();
    draw_now(vtc);
}

#[gpui::test]
fn sidebar_popover_window_opens_after_dwell_non_intersecting_and_closes_on_leave(
    cx: &mut TestAppContext,
) {
    let (view, vtc, c1, _c2, _p) = mount_popover_fixture(cx);
    let id = c1.id();
    let row_sel = format!("chat-{id}");
    let row_b = bounds_of(vtc, &row_sel);
    let focus_before = vtc.update(|window, app_cx| window.focused(app_cx));

    move_mouse(vtc, row_b.center());
    advance_ms(vtc, 100);
    assert!(
        vtc.debug_bounds("chat-hover-popover").is_none(),
        "popover must not appear before dwell completes (no flicker on fast pass)"
    );

    advance_ms(vtc, 260);
    let pop_b = vtc
        .debug_bounds("chat-hover-popover")
        .unwrap_or_else(|| panic!("popover must be visible after hover dwell"));
    let title_b = vtc
        .debug_bounds("chat-hover-popover-title")
        .unwrap_or_else(|| panic!("popover title line must have bounds"));
    let ctx0 = vtc
        .debug_bounds("chat-hover-popover-ctx-0")
        .unwrap_or_else(|| panic!("context line 0 rendered"));
    let ctx1 = vtc
        .debug_bounds("chat-hover-popover-ctx-1")
        .unwrap_or_else(|| panic!("context line 1 rendered"));

    // Control arm for overlap_area oracle: same rect with itself has positive area.
    let self_area = overlap_area(row_b, row_b);
    assert!(
        self_area > 0.0,
        "overlap_area control arm on identical rect must be > 0"
    );
    assert_eq!(
        overlap_area(pop_b, row_b),
        0.0,
        "popover rect must not intersect hovered row rect"
    );
    assert!(
        pop_b.origin.x >= row_b.origin.x + row_b.size.width,
        "popover must be to the right of the row"
    );
    assert!(
        title_b.size.height <= px(28.0),
        "title must render on ONE line (height <= 28px), got {:?}",
        title_b.size.height
    );
    assert!(
        title_b.size.width <= px(421.0),
        "title width bounded by ~420px max width"
    );
    assert!(
        ctx0.origin.y >= title_b.origin.y && ctx1.origin.y >= ctx0.origin.y,
        "context lines below title"
    );
    assert!(
        pop_b.origin.x + pop_b.size.width <= px(1280.0),
        "popover stays within window width"
    );

    let content = crate::sidebar_popover::popover_content(
        &c1,
        &view.update(vtc, |v, _| v.state.projects.clone()),
        SystemTime::now(),
    );
    assert_eq!(content.context_lines[0], "Alpha Project");
    assert_eq!(content.context_lines[1], "/work/alpha-project");

    // Popover never steals focus and row click still switches chat while popover shown.
    let focus_after_open = vtc.update(|window, app_cx| window.focused(app_cx));
    assert!(
        focus_before == focus_after_open,
        "popover opening must not steal keyboard focus"
    );
    vtc.simulate_click(row_b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert_eq!(
        view.update(vtc, |v, _| v.state.current),
        Some(id),
        "row click switches chat while popover shown"
    );

    move_mouse(vtc, point(px(900.0), px(500.0)));
    advance_ms(vtc, 50);
    assert!(
        vtc.debug_bounds("chat-hover-popover").is_none(),
        "popover dismisses on pointer leave from row"
    );
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);
}

#[gpui::test]
fn sidebar_popover_window_switching_rows_dwells_and_never_overlaps(cx: &mut TestAppContext) {
    let (_view, vtc, c1, c2, _p) = mount_popover_fixture(cx);
    let row1 = bounds_of(vtc, &format!("chat-{}", c1.id()));
    move_mouse(vtc, row1.center());
    advance_ms(vtc, 400);
    let p1 = vtc
        .debug_bounds("chat-hover-popover")
        .unwrap_or_else(|| panic!("popover shown for row 1"));
    assert_eq!(overlap_area(p1, row1), 0.0);

    let row2 = bounds_of(vtc, &format!("chat-{}", c2.id()));
    move_mouse(vtc, row2.center());
    assert!(
        vtc.debug_bounds("chat-hover-popover").is_none(),
        "switching rows resets dwell so popover does not linger over old/new row"
    );
    advance_ms(vtc, 400);
    let p2 = vtc
        .debug_bounds("chat-hover-popover")
        .unwrap_or_else(|| panic!("popover shown for row 2 after dwell"));
    assert_eq!(
        overlap_area(p2, row2),
        0.0,
        "popover for row 2 must not intersect row 2"
    );
    assert!(p2.origin.x >= row2.origin.x + row2.size.width);
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);
}
