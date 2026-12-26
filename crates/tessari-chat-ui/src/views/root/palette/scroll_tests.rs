//! Window regression tests: slash palette keyboard selection scrolls the options
//! list so the highlighted row always stays inside the visible viewport.

use std::sync::Arc;

use gpui::{
    point, px, AnyWindowHandle, Bounds, Entity, Focusable, Pixels, TestAppContext,
    VisualTestContext,
};

use super::RootView;
use crate::views::test_store::{sample_chat, FakeStore};
use crate::SkillItem;

const EXTRA_SKILL_COUNT: usize = 30;

fn extra_skills() -> Vec<SkillItem> {
    (0..EXTRA_SKILL_COUNT)
        .map(|i| SkillItem {
            id: format!("custom:pal-scroll-skill-{i}"),
            name: format!("pal-scroll-skill-{i}"),
            description: format!("Palette scroll fixture skill {i}"),
            source: "custom".to_string(),
            path: format!("/tmp/pal-scroll-skill-{i}"),
            enabled: true,
            load_error: None,
        })
        .collect()
}

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn window_handle(vtc: &mut VisualTestContext) -> AnyWindowHandle {
    vtc.update(|window, _cx| window.window_handle())
}

fn selector_bounds(vtc: &mut VisualTestContext, selector: &str) -> Bounds<Pixels> {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    vtc.debug_bounds(leaked)
        .unwrap_or_else(|| panic!("missing debug selector {selector}"))
}

fn open_palette(cx: &mut TestAppContext) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::with_chat_and_skills(
        sample_chat(1),
        extra_skills(),
    ));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(px(1200.0), px(900.0)));
    draw_now(vtc);
    draw_now(vtc);
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    draw_now(vtc);
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, "/");
    draw_now(vtc);
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.palette_open),
        "slash opens palette"
    );
    let rows_len = view.read_with(vtc, |v, cx| v.palette_rows(cx).len());
    assert!(
        rows_len >= 25,
        "fixture must exceed 7 visible rows: rows_len={rows_len}"
    );
    (view, vtc)
}

fn press_and_draw(vtc: &mut VisualTestContext, keys: &str) {
    let wh = window_handle(vtc);
    vtc.cx.simulate_keystrokes(wh, keys);
    draw_now(vtc);
    draw_now(vtc);
}

fn assert_selected_visible(view: &Entity<RootView>, vtc: &mut VisualTestContext, context: &str) {
    let (idx, rows_len, off_y, max_off_y) = view.read_with(vtc, |v, cx| {
        (
            v.palette_index,
            v.palette_rows(cx).len(),
            v.palette_options_scroll.offset().y,
            v.palette_options_scroll.max_offset().y,
        )
    });
    assert!(
        idx < rows_len,
        "{context}: index {idx} < rows_len {rows_len}"
    );
    let list = selector_bounds(vtc, "command-palette-options");
    let row = selector_bounds(vtc, &format!("palette-row-{idx}"));
    assert!(
        (f32::from(row.size.height) - 28.0).abs() < 0.5,
        "{context}: expected 28px palette row at {idx}, got {:?}",
        row.size.height
    );
    let top_ok = f32::from(row.origin.y) >= f32::from(list.origin.y) - 1.0;
    let bottom_ok = f32::from(row.origin.y + row.size.height)
        <= f32::from(list.origin.y + list.size.height) + 1.0;
    assert!(
        top_ok && bottom_ok,
        "{context}: selected row {idx} not visible inside options viewport: row_y={:?}..{:?} list_y={:?}..{:?} (idx={idx}/{rows_len}, offset_y={off_y:?}, max_offset_y={max_off_y:?})",
        row.origin.y,
        row.origin.y + row.size.height,
        list.origin.y,
        list.origin.y + list.size.height
    );
}

#[gpui::test]
fn palette_scroll_down_moves_list_to_keep_selection_visible(cx: &mut TestAppContext) {
    let (view, vtc) = open_palette(cx);
    assert_selected_visible(&view, vtc, "initial selection 0");
    for step in 1..=15_usize {
        press_and_draw(vtc, "down");
        assert_eq!(
            view.read_with(vtc, |v, _| v.palette_index),
            step,
            "down press {step} moves selection by one"
        );
        assert_selected_visible(&view, vtc, &format!("after {step} downs"));
    }
    let off_y = view.read_with(vtc, |v, _| v.palette_options_scroll.offset().y);
    assert!(
        off_y < px(-20.0),
        "scrolling to row 15 moves list scroll offset upward (off_y={off_y:?})"
    );
    // Extra idle frames must not snap the list back: active_item is cleared after reveal.
    draw_now(vtc);
    draw_now(vtc);
    assert_selected_visible(&view, vtc, "after two extra idle frames");
}

#[gpui::test]
fn palette_scroll_up_and_wrap_keep_selection_visible(cx: &mut TestAppContext) {
    let (view, vtc) = open_palette(cx);
    let rows_len = view.read_with(vtc, |v, cx| v.palette_rows(cx).len());
    let last = rows_len - 1;

    press_and_draw(vtc, "up");
    assert_eq!(view.read_with(vtc, |v, _| v.palette_index), last);
    assert_selected_visible(&view, vtc, "wrap Up from 0 to last");

    press_and_draw(vtc, "down");
    assert_eq!(view.read_with(vtc, |v, _| v.palette_index), 0);
    assert_selected_visible(&view, vtc, "wrap Down from last to 0");

    for step in 0..12_usize {
        press_and_draw(vtc, "down");
        assert_selected_visible(&view, vtc, &format!("down to {step}"));
    }
    for expected in (0..12_usize).rev() {
        press_and_draw(vtc, "up");
        assert_eq!(view.read_with(vtc, |v, _| v.palette_index), expected);
        assert_selected_visible(&view, vtc, &format!("up back to {expected}"));
    }
    let list = selector_bounds(vtc, "command-palette-options");
    let row0 = selector_bounds(vtc, "palette-row-0");
    let gap_top = f32::from(row0.origin.y) - f32::from(list.origin.y);
    assert!(
        gap_top.abs() < 6.0,
        "returning to row 0 brings list back near top (gap_top={gap_top})"
    );
}

#[gpui::test]
fn palette_scroll_search_change_and_reopen_reset_to_top(cx: &mut TestAppContext) {
    let (view, vtc) = open_palette(cx);
    for _ in 0..12_usize {
        press_and_draw(vtc, "down");
    }
    let list = selector_bounds(vtc, "command-palette-options");
    let row0_before = selector_bounds(vtc, "palette-row-0");
    assert!(
        f32::from(row0_before.origin.y + row0_before.size.height)
            < f32::from(list.origin.y) - 20.0,
        "control arm: before query change row 0 is scrolled above viewport (row0={:?}, list_top={:?})",
        row0_before.origin.y,
        list.origin.y
    );

    press_and_draw(vtc, "s c r o l l");
    assert_eq!(
        view.read_with(vtc, |v, _| v.palette_index),
        0,
        "typing search query resets palette_index to 0"
    );
    let matched_rows = view.read_with(vtc, |v, cx| v.palette_rows(cx).len());
    assert!(
        matched_rows >= 25,
        "non-absorber control: query keeps list scrollable (matched_rows={matched_rows})"
    );
    assert_selected_visible(&view, vtc, "after search query reset while scrolled");

    // Simulate user wheel-scrolling away from top on full list and closing/reopening.
    press_and_draw(vtc, "escape");
    assert!(!view.read_with(vtc, |v, _| v.palette_open));
    let fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    draw_now(vtc);
    press_and_draw(vtc, "/");
    assert!(
        view.read_with(vtc, |v, _| v.palette_open),
        "slash opens palette"
    );

    view.update(vtc, |v, _| {
        v.palette_options_scroll
            .set_offset(point(px(0.0), px(-240.0)));
    });
    draw_now(vtc);
    draw_now(vtc);
    let list_full = selector_bounds(vtc, "command-palette-options");
    let row0_scrolled = selector_bounds(vtc, "palette-row-0");
    assert!(
        f32::from(row0_scrolled.origin.y) < f32::from(list_full.origin.y) - 20.0,
        "control arm: manual scroll offset moves row 0 above viewport (row0_y={:?}, list_top={:?})",
        row0_scrolled.origin.y,
        list_full.origin.y
    );

    press_and_draw(vtc, "escape");
    assert!(!view.read_with(vtc, |v, _| v.palette_open));
    let off_before_reopen = view.read_with(vtc, |v, _| v.palette_options_scroll.offset().y);
    assert!(
        off_before_reopen < px(-50.0),
        "control arm: close itself leaves scroll offset non-zero (off_before_reopen={off_before_reopen:?})"
    );
    let fh2 = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    vtc.update(|window, cx| fh2.focus(window, cx));
    draw_now(vtc);
    press_and_draw(vtc, "/");
    assert!(
        view.read_with(vtc, |v, _| v.palette_open),
        "slash reopens palette"
    );
    assert_eq!(view.read_with(vtc, |v, _| v.palette_index), 0);
    assert_selected_visible(&view, vtc, "after reopening palette");
}
