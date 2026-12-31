use gpui::{px, Modifiers, TestAppContext};

use super::super::task_row::tasks_island_style;
use super::super::tasks::tasks_toggle_label;
use super::helpers::{bounds, draw_now, mount_popover_fixture};
use crate::app::TaskItem;
use crate::app_settings::AppSettings;
use crate::theme::ThemePalette;

fn glass_theme(palette: ThemePalette) -> crate::theme::Theme {
    let mut s = AppSettings::default();
    s.appearance.theme_palette = palette;
    s.appearance.to_theme()
}

#[test]
fn tasks_island_pill_resting_style_bg_alpha_positive_in_glass_themes() {
    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        let theme = glass_theme(palette);
        let closed = tasks_island_style(&theme, false);
        assert!(
            closed.bg.a > 0.0,
            "C15 collapsed resting tasks island must have persistent bg alpha > 0 in {palette:?} (got alpha={})",
            closed.bg.a
        );
        assert!(
            closed.border.a > 0.0,
            "C15 tasks island hairline border must be visible in {palette:?}"
        );
    }
}

#[test]
fn tasks_island_pill_open_style_bg_alpha_positive_and_distinct_state() {
    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        let theme = glass_theme(palette);
        let closed = tasks_island_style(&theme, false);
        let open = tasks_island_style(&theme, true);
        assert!(
            open.bg.a > 0.0 && closed.bg.a > 0.0,
            "C15 open and closed island backgrounds must both be non-transparent in {palette:?} (open alpha={}, closed alpha={})",
            open.bg.a,
            closed.bg.a
        );
        assert!(
            closed.bg != open.bg || closed.border != open.border,
            "C15 open vs closed island must differ in bg or border token (non-color channel)"
        );
    }
}

#[test]
fn tasks_island_pill_bounds_height_and_row_alignment_match_queue_pill() {
    let mut cx = TestAppContext::single();
    let (_view, vtc) = mount_popover_fixture(&mut cx, 4, true, false);
    let pill = bounds(vtc, "send-queue-pill");
    let btn = bounds(vtc, "tasks-toggle-button");
    let row = bounds(vtc, "queue-tasks-header-row");

    let y_diff = (f32::from(pill.origin.y) - f32::from(btn.origin.y)).abs();
    assert!(
        y_diff <= 1.0,
        "C15 tasks island and queue pill must share row Y baseline within 1px (pill_y={}, btn_y={})",
        f32::from(pill.origin.y),
        f32::from(btn.origin.y)
    );
    let h_diff = (f32::from(pill.size.height) - f32::from(btn.size.height)).abs();
    assert!(
        h_diff <= 1.0,
        "C15 tasks island pill height must match send-queue-pill within 1px (pill_h={}, btn_h={}, diff={h_diff})",
        f32::from(pill.size.height),
        f32::from(btn.size.height)
    );
    assert!(
        f32::from(btn.origin.x) + f32::from(btn.size.width) <= f32::from(pill.origin.x),
        "tasks island stays left of queue pill without overlap"
    );
    assert!(
        f32::from(btn.origin.y) >= f32::from(row.origin.y) - 0.5,
        "tasks island sits on queue-tasks-header-row"
    );
}

#[test]
fn tasks_island_pill_label_unchanged_and_click_toggles_popover_with_matching_size() {
    let sample = vec![
        TaskItem {
            content: "done task".to_string(),
            done: true,
        },
        TaskItem {
            content: "open task".to_string(),
            done: false,
        },
    ];
    assert_eq!(tasks_toggle_label(&sample, false), "Tasks · 1/2 done   [+]");
    assert_eq!(tasks_toggle_label(&sample, true), "Tasks · 1/2 done   [-]");

    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_popover_fixture(&mut cx, 4, true, false);

    // First real click on uncovered tasks-toggle-button opens popover.
    let btn0 = bounds(vtc, "tasks-toggle-button");
    assert!(vtc.debug_bounds("tasks-popover-panel").is_none());
    vtc.simulate_click(btn0.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "click on tasks-toggle-button opens tasks popover"
    );
    assert!(vtc.debug_bounds("tasks-popover-panel").is_some());

    // Open island pill keeps matching geometry next to queue pill.
    let pill_open = bounds(vtc, "send-queue-pill");
    let btn_open = bounds(vtc, "tasks-toggle-button");
    let h_diff_open = (f32::from(pill_open.size.height) - f32::from(btn_open.size.height)).abs();
    assert!(
        h_diff_open <= 1.0,
        "C15 open island pill height still matches queue pill (pill_h={}, btn_h={})",
        f32::from(pill_open.size.height),
        f32::from(btn_open.size.height)
    );

    // Close via visible close cross button inside panel top.
    let close_b = bounds(vtc, "tasks-popover-close-x");
    vtc.simulate_click(close_b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "close cross closes tasks popover"
    );
    assert!(vtc.debug_bounds("tasks-popover-panel").is_none());

    // Second real click on uncovered tasks-toggle-button reopens popover (toggle authority proven).
    let btn_re = bounds(vtc, "tasks-toggle-button");
    let panel_absent = vtc.debug_bounds("tasks-popover-panel").is_none();
    assert!(panel_absent && btn_re.center().y > px(0.0));
    vtc.simulate_click(btn_re.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        view.read_with(vtc, |v, _| v.state.tasks_popover_open),
        "second direct click on uncovered tasks-toggle-button reopens popover"
    );
    assert!(vtc.debug_bounds("tasks-popover-panel").is_some());
}
