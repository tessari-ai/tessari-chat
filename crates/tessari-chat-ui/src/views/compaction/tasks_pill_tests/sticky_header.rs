use gpui::{point, px, Focusable, Modifiers, TestAppContext};

use super::helpers::{bounds, draw_now, mount_popover_fixture, press_escape, scroll_tasks_to};

#[test]
fn tasks_popover_sticky_header_close_stays_fixed_while_inner_rows_scroll() {
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_popover_fixture(&mut cx, 40, true, true);
    scroll_tasks_to(&view, vtc, 0.0);
    let panel0 = bounds(vtc, "tasks-popover-panel");
    let close0 = bounds(vtc, "tasks-popover-close-x");
    let row0_before = bounds(vtc, "tasks-popover-row-0");

    scroll_tasks_to(&view, vtc, -320.0);
    let panel1 = bounds(vtc, "tasks-popover-panel");
    let close1 = bounds(vtc, "tasks-popover-close-x");
    let row0_after = bounds(vtc, "tasks-popover-row-0");
    let off_after = view.read_with(vtc, |v, _| f32::from(v.tasks_popover_scroll.offset().y));

    assert!(
        off_after < -50.0,
        "control arm: scroll handle offset must move away from 0 (off_after={off_after})"
    );
    assert!(
        f32::from(row0_before.origin.y - row0_after.origin.y) > 100.0,
        "control arm: list row 0 must move upward when inner list scrolls (before={:?}, after={:?})",
        row0_before.origin.y,
        row0_after.origin.y
    );
    assert!(
        f32::from(close1.origin.y - close0.origin.y).abs() <= 0.5,
        "C13 sticky close button Y must NOT move when tasks list scrolls (before={:?}, after={:?})",
        close0.origin.y,
        close1.origin.y
    );
    assert!(
        f32::from(panel1.origin.y - panel0.origin.y).abs() <= 0.5
            && f32::from(panel1.size.height) <= 321.0,
        "panel outer frame stays bounded and stationary"
    );
}

#[test]
fn tasks_popover_sticky_header_inner_list_container_bounds_structure() {
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_popover_fixture(&mut cx, 40, true, true);
    scroll_tasks_to(&view, vtc, 0.0);
    let panel0 = bounds(vtc, "tasks-popover-panel");
    let row39_top0 = f32::from(bounds(vtc, "tasks-popover-row-39").origin.y);
    let panel_bottom0 = f32::from(panel0.origin.y) + f32::from(panel0.size.height);
    assert!(
        row39_top0 > panel_bottom0,
        "fixture control: last row 39 starts below initial panel bottom before scrolling"
    );

    scroll_tasks_to(&view, vtc, -10000.0);
    let list = bounds(vtc, "tasks-popover-list");
    let header = bounds(vtc, "tasks-popover-header");
    let panel = bounds(vtc, "tasks-popover-panel");
    let list_top = f32::from(list.origin.y);
    let list_bottom = list_top + f32::from(list.size.height);
    let header_bottom = f32::from(header.origin.y) + f32::from(header.size.height);
    let panel_bottom = f32::from(panel.origin.y) + f32::from(panel.size.height);

    assert!(
        header_bottom <= list_top + 2.0,
        "fixed header sits above non-overlapping inner list"
    );
    assert!(
        list_bottom <= panel_bottom + 1.0,
        "inner list stays within outer bounded panel"
    );
    assert!(
        list.size.height > px(80.0),
        "inner list has usable visible height"
    );

    let off_clamped = view.read_with(vtc, |v, _| f32::from(v.tasks_popover_scroll.offset().y));
    assert!(
        off_clamped < -50.0 && off_clamped > -5000.0,
        "control arm: scroll handle offset clamped to finite bottom range (off={off_clamped})"
    );

    let row39 = bounds(vtc, "tasks-popover-row-39");
    let row39_top = f32::from(row39.origin.y);
    let row39_bottom = row39_top + f32::from(row39.size.height);
    assert!(
        row39_top >= list_top - 1.0 && row39_bottom <= list_bottom + 2.0,
        "last task row 39 becomes reachable inside inner list viewport after bottom scroll (row39={row39_top}..{row39_bottom}, list={list_top}..{list_bottom})"
    );
}

#[test]
fn tasks_popover_sticky_header_close_click_after_scroll_closes_popover() {
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_popover_fixture(&mut cx, 40, true, true);
    scroll_tasks_to(&view, vtc, -360.0);

    let panel = bounds(vtc, "tasks-popover-panel");
    let close = bounds(vtc, "tasks-popover-close-x");
    let close_rel_y = f32::from(close.origin.y) - f32::from(panel.origin.y);
    assert!(
        (0.0..=80.0).contains(&close_rel_y),
        "after scrolling, close button must still sit near panel top (rel_y={close_rel_y})"
    );

    vtc.simulate_click(close.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "close button click closes popover after scrolling"
    );
    assert!(vtc.debug_bounds("tasks-popover-panel").is_none());
}

#[test]
fn tasks_popover_sticky_header_escape_and_backdrop_dismiss_after_scroll() {
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_popover_fixture(&mut cx, 40, true, true);
    scroll_tasks_to(&view, vtc, 0.0);
    let close0 = bounds(vtc, "tasks-popover-close-x");
    scroll_tasks_to(&view, vtc, -280.0);
    let close1 = bounds(vtc, "tasks-popover-close-x");
    assert!(
        f32::from(close1.origin.y - close0.origin.y).abs() <= 0.5,
        "close button stays stationary before keyboard dismissal"
    );

    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    draw_now(vtc);
    press_escape(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "Escape closes popover when composer holds focus"
    );
    assert!(vtc.debug_bounds("tasks-popover-panel").is_none());

    view.update(vtc, |v, cx| {
        v.state.tasks_popover_open = true;
        v.tasks_popover_scroll
            .set_offset(point(px(0.0), px(-200.0)));
        cx.notify();
    });
    draw_now(vtc);
    assert!(vtc.debug_bounds("tasks-popover-panel").is_some());
    let panel = bounds(vtc, "tasks-popover-panel");
    let backdrop = bounds(vtc, "tasks-popover-backdrop");
    let outside = point(
        backdrop.origin.x + backdrop.size.width - px(24.0),
        backdrop.origin.y + px(24.0),
    );
    assert!(!panel.contains(&outside), "outside point is outside panel");
    vtc.simulate_click(outside, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "backdrop outside click still closes popover after scroll"
    );
}

#[test]
fn tasks_popover_sticky_header_reopen_keeps_close_sticky_and_toggle_opens() {
    use gpui::point;

    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_popover_fixture(&mut cx, 40, true, true);
    scroll_tasks_to(&view, vtc, -300.0);
    let close_after_first_scroll = bounds(vtc, "tasks-popover-close-x");
    assert!(close_after_first_scroll.origin.y > px(150.0));

    // Close via outside backdrop click at a point strictly outside panel bounds.
    let panel_b = bounds(vtc, "tasks-popover-panel");
    let backdrop = bounds(vtc, "tasks-popover-backdrop");
    let outside = point(
        backdrop.origin.x + backdrop.size.width - px(24.0),
        backdrop.origin.y + px(24.0),
    );
    assert!(
        !panel_b.contains(&outside),
        "outside point must lie outside panel"
    );
    vtc.simulate_click(outside, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "backdrop click closes popover after inner list scroll"
    );
    assert!(vtc.debug_bounds("tasks-popover-panel").is_none());

    // Reopen via real click on uncovered tasks-toggle-button.
    let toggle_b = bounds(vtc, "tasks-toggle-button");
    vtc.simulate_click(toggle_b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "real click on uncovered tasks-toggle-button reopens popover"
    );
    assert!(vtc.debug_bounds("tasks-popover-panel").is_some());

    let close_reopened0 = bounds(vtc, "tasks-popover-close-x");
    scroll_tasks_to(&view, vtc, -240.0);
    let close_reopened1 = bounds(vtc, "tasks-popover-close-x");
    assert!(
        f32::from(close_reopened1.origin.y - close_reopened0.origin.y).abs() <= 0.5,
        "close button remains sticky after close/reopen cycle and second scroll"
    );
}
