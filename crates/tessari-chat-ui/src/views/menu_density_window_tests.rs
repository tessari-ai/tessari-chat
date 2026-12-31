//! Headless `RootView` window tests for `GOAL-011` bottom bar and `More` geometry.

use std::sync::Arc;

use gpui::{point, px, size, Entity, Modifiers, TestAppContext, VisualTestContext};

use super::RootView;
use crate::app::{Message, NavSection};
use crate::menu_density::{
    bottom_row_height_px, card_gap_px, expected_bottom_nav_height_px, expected_more_card_height_px,
    icon_slot_px, more_row_height_px, outer_inset_px, right_slot_px, row_px_px,
};
use crate::theme::Theme;
use crate::views::test_store::{sample_chat, FakeStore};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sel_leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn bounds_for(vtc: &mut VisualTestContext, selector: &str) -> gpui::Bounds<gpui::Pixels> {
    vtc.debug_bounds(sel_leak(selector))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"))
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let b = bounds_for(vtc, selector);
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn mount(cx: &mut TestAppContext) -> (Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let chat = sample_chat(1);
    let store = Arc::new(FakeStore {
        chats: vec![chat.clone()],
        ..Default::default()
    });
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Chats), cx);
        v.dispatch(Message::ChatsLoaded(vec![chat]), cx);
    });
    vtc.simulate_resize(size(px(1280.0), px(1000.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn ensure_more_closed(view: &Entity<RootView>, vtc: &mut VisualTestContext) {
    if view.read_with(vtc, |v, _| v.state.sidebar_more_open) {
        click_selector(vtc, "bottom-nav-more");
    }
}

#[gpui::test]
fn mc3_window_more_open_5_items_centered_geometry_and_viewport(cx: &mut TestAppContext) {
    let (view, vtc) = mount(cx);
    let t = Theme::dark();
    click_selector(vtc, "bottom-nav-more");
    assert!(
        view.read_with(vtc, |v, _| v.state.sidebar_more_open),
        "More opened by click"
    );
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);

    let bar = bounds_for(vtc, "bottom-nav-bar");
    let bar_h = f32::from(bar.size.height);
    let exp_bar = expected_bottom_nav_height_px(&t);
    assert!(
        (bar_h - exp_bar).abs() < 0.6,
        "bottom bar height {bar_h} == helper {exp_bar}"
    );
    assert!(bar_h < 256.0, "bottom bar compact vs 256px baseline");

    let pop = bounds_for(vtc, "sidebar-more-menu");
    assert!(
        (f32::from(pop.size.width) - 188.0).abs() < 0.5,
        "popup width 188px"
    );
    let pop_h = f32::from(pop.size.height);
    assert!(
        (f32::from(pop.size.height) - expected_more_card_height_px(&t)).abs() < 1.0,
        "4-item More card height {pop_h} == helper {} (expected 150px)",
        expected_more_card_height_px(&t)
    );
    let trig_b = bounds_for(vtc, "bottom-nav-more");
    let trig_cy = f32::from(trig_b.origin.y) + f32::from(trig_b.size.height) / 2.0;
    let pop_cy = f32::from(pop.origin.y) + f32::from(pop.size.height) / 2.0;
    assert!(
        (pop_cy - trig_cy).abs() <= 2.0,
        "flyout center_y {pop_cy} must match More trigger center_y {trig_cy} (delta={})",
        (pop_cy - trig_cy).abs()
    );

    // Popup inside viewport (1280x1000).
    let px0 = f32::from(pop.origin.x);
    let py0 = f32::from(pop.origin.y);
    let px1 = px0 + f32::from(pop.size.width);
    let py1 = py0 + f32::from(pop.size.height);
    assert!(
        px0 >= 0.0 && py0 >= 0.0 && px1 <= 1280.0 && py1 <= 1000.0,
        "popup inside viewport: {px0}..{px1} x {py0}..{py1}"
    );

    let mut prev_row: Option<gpui::Bounds<gpui::Pixels>> = None;
    let mut first_cols: Option<(f32, f32, f32)> = None;
    let more_items = crate::app::sidebar_more_nav();
    for (i, (_sec, label, _icon)) in more_items.iter().enumerate() {
        let row = bounds_for(vtc, &format!("more-item-{label}"));
        let rh = f32::from(row.size.height);
        assert!(
            (rh - more_row_height_px(&t)).abs() < 0.6,
            "item {i} ({label}) row height {rh} == {}",
            more_row_height_px(&t)
        );
        assert!(
            rh < 42.0,
            "More item row strictly smaller than 42px baseline"
        );
        assert!(rh >= 28.0, "row hit floor 28px");

        if let Some(pb) = prev_row {
            let prev_bottom = f32::from(pb.origin.y) + f32::from(pb.size.height);
            let gap = f32::from(row.origin.y) - prev_bottom;
            assert!(gap >= -0.05, "rows non-overlapping gap={gap} >= 0");
            assert!(
                (gap - card_gap_px(&t)).abs() < 0.6,
                "row gap {gap} == card_gap helper {}",
                card_gap_px(&t)
            );
        }
        prev_row = Some(row);

        let ic = bounds_for(vtc, &format!("more-icon-{label}"));
        let lb = bounds_for(vtc, &format!("more-label-{label}"));
        let ch = bounds_for(vtc, &format!("more-chevron-{label}"));
        assert!(
            (f32::from(ic.size.width) - icon_slot_px(&t)).abs() < 0.6,
            "fixed icon slot width 16px"
        );
        assert!(
            (f32::from(ch.size.width) - right_slot_px(&t)).abs() < 0.6,
            "fixed right chevron slot width 12px"
        );

        let row_cy = f32::from(row.origin.y) + f32::from(row.size.height) / 2.0;
        let ic_cy = f32::from(ic.origin.y) + f32::from(ic.size.height) / 2.0;
        let lb_cy = f32::from(lb.origin.y) + f32::from(lb.size.height) / 2.0;
        let ch_cy = f32::from(ch.origin.y) + f32::from(ch.size.height) / 2.0;
        assert!(
            (ic_cy - row_cy).abs() <= 1.5 && (lb_cy - row_cy).abs() <= 1.5 && (ch_cy - row_cy).abs() <= 1.5,
            "More item {label} vertical centers vs row center {row_cy}: icon delta={} label delta={} chevron delta={}",
            (ic_cy - row_cy).abs(),
            (lb_cy - row_cy).abs(),
            (ch_cy - row_cy).abs()
        );

        let icon_right = f32::from(ic.origin.x) + f32::from(ic.size.width);
        let label_x = f32::from(lb.origin.x);
        let label_right = label_x + f32::from(lb.size.width);
        let chev_x = f32::from(ch.origin.x);
        assert!(
            icon_right <= label_x + 0.5,
            "icon right <= label x (no overlap): {icon_right} <= {label_x}"
        );
        assert!(
            label_right <= chev_x + 0.5,
            "label right <= chevron x (no overlap): {label_right} <= {chev_x}"
        );
        assert!(row_px_px(&t) >= 8.0, "row px floor 8px");
        assert!(outer_inset_px(&t) >= 4.0, "card outer inset >=4px");

        let cols = (f32::from(ic.origin.x), label_x, chev_x);
        if let Some((c0, c1, c2)) = first_cols {
            assert!(
                (cols.0 - c0).abs() < 0.5 && (cols.1 - c1).abs() < 0.5 && (cols.2 - c2).abs() < 0.5,
                "columns aligned across rows: {cols:?} vs {first_cols:?}"
            );
        } else {
            first_cols = Some(cols);
        }
    }

    for label in ["Library", "Search", "Monitor", "Settings"] {
        let row = bounds_for(vtc, &format!("bottom-nav-row-{label}"));
        let row_cy = f32::from(row.origin.y) + f32::from(row.size.height) / 2.0;
        let ic = bounds_for(vtc, &format!("bottom-icon-{label}"));
        let lb = bounds_for(vtc, &format!("bottom-label-{label}"));
        let ic_cy = f32::from(ic.origin.y) + f32::from(ic.size.height) / 2.0;
        let lb_cy = f32::from(lb.origin.y) + f32::from(lb.size.height) / 2.0;
        assert!(
            (ic_cy - row_cy).abs() <= 1.5 && (lb_cy - row_cy).abs() <= 1.5,
            "bottom row {label} vertical centers vs row {row_cy}: icon delta={} label delta={}",
            (ic_cy - row_cy).abs(),
            (lb_cy - row_cy).abs()
        );
    }
    let tr_cy = f32::from(trig_b.origin.y) + f32::from(trig_b.size.height) / 2.0;
    let ti = bounds_for(vtc, "more-trigger-icon");
    let tl = bounds_for(vtc, "more-trigger-label");
    let ti_cy = f32::from(ti.origin.y) + f32::from(ti.size.height) / 2.0;
    let tl_cy = f32::from(tl.origin.y) + f32::from(tl.size.height) / 2.0;
    assert!(
        (ti_cy - tr_cy).abs() <= 1.5 && (tl_cy - tr_cy).abs() <= 1.5,
        "More trigger centers vs row {tr_cy}: icon delta={} label delta={}",
        (ti_cy - tr_cy).abs(),
        (tl_cy - tr_cy).abs()
    );
}

#[gpui::test]
fn mc3_window_all_five_more_items_click_navigates_exactly_and_closes(cx: &mut TestAppContext) {
    let (view, vtc) = mount(cx);
    for (section, label, _icon) in crate::app::sidebar_more_nav() {
        ensure_more_closed(&view, vtc);
        click_selector(vtc, "bottom-nav-more");
        assert!(
            view.read_with(vtc, |v, _| v.state.sidebar_more_open),
            "More opened for {label}"
        );
        assert!(vtc.debug_bounds("sidebar-more-menu").is_some());
        click_selector(vtc, &format!("more-item-{label}"));
        assert_eq!(
            view.read_with(vtc, |v, _| v.state.nav),
            section,
            "clicking More item {label} navigates to exact NavSection"
        );
        assert!(
            !view.read_with(vtc, |v, _| v.state.sidebar_more_open),
            "More closes after Nav {label}"
        );
        assert!(
            vtc.debug_bounds("sidebar-more-menu").is_none(),
            "popup unmounted after click"
        );
        assert_eq!(crate::app::sidebar_more_nav().len(), 4);
    }
}

#[gpui::test]
fn mc3_window_compact_trigger_dismissal_paths_and_narrow_viewport(cx: &mut TestAppContext) {
    let (view, vtc) = mount(cx);
    let t = Theme::dark();

    // 4 primary bottom rows and More trigger all exact compact height 32px (baseline 48px).
    for label in ["Library", "Search", "Monitor", "Settings"] {
        let r = bounds_for(vtc, &format!("bottom-nav-row-{label}"));
        let h = f32::from(r.size.height);
        assert!(
            (h - bottom_row_height_px(&t)).abs() < 0.6,
            "primary {label} height {h} == 32px"
        );
        assert!(h < 48.0, "primary {label} compact vs 48px baseline");
    }
    let more_r = bounds_for(vtc, "bottom-nav-more");
    assert!((f32::from(more_r.size.height) - bottom_row_height_px(&t)).abs() < 0.6);
    let trig_ch = bounds_for(vtc, "more-trigger-chevron");
    assert!((f32::from(trig_ch.size.width) - right_slot_px(&t)).abs() < 0.6);

    // Pre-existing physical trigger click sequence: second click fires on_mouse_down_out (CloseSidebarMore)
    // before on_click (ToggleSidebarMore), so flyout stays open. Preserve verbatim; CloseSidebarMore closes.
    ensure_more_closed(&view, vtc);
    click_selector(vtc, "bottom-nav-more");
    assert!(view.read_with(vtc, |v, _| v.state.sidebar_more_open));
    click_selector(vtc, "bottom-nav-more");
    assert!(
        view.read_with(vtc, |v, _| v.state.sidebar_more_open),
        "pre-existing down-out then toggle order keeps menu open"
    );
    view.update(vtc, |v, cx| v.dispatch(Message::CloseSidebarMore, cx));
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.state.sidebar_more_open),
        "CloseSidebarMore closes popup"
    );
    assert!(vtc.debug_bounds("sidebar-more-menu").is_none());

    // Dismissal 2: existing on_mouse_down_out outside click closes popup.
    click_selector(vtc, "bottom-nav-more");
    assert!(view.read_with(vtc, |v, _| v.state.sidebar_more_open));
    let outside_pos = point(px(1150.0), px(80.0));
    vtc.simulate_click(outside_pos, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !view.read_with(vtc, |v, _| v.state.sidebar_more_open),
        "outside click closes More via on_mouse_down_out"
    );
    assert!(vtc.debug_bounds("sidebar-more-menu").is_none());

    // Narrow viewport resilience: 760x640 window -> popup still inside viewport, 4 items non-overlap at 28px.
    vtc.simulate_resize(size(px(760.0), px(640.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    ensure_more_closed(&view, vtc);
    click_selector(vtc, "bottom-nav-more");
    assert!(view.read_with(vtc, |v, _| v.state.sidebar_more_open));
    let pop = bounds_for(vtc, "sidebar-more-menu");
    let x0 = f32::from(pop.origin.x);
    let y0 = f32::from(pop.origin.y);
    let x1 = x0 + f32::from(pop.size.width);
    let y1 = y0 + f32::from(pop.size.height);
    assert!(
        x0 >= 0.0 && y0 >= 0.0 && x1 <= 760.0 && y1 <= 640.0,
        "narrow viewport popup inside: {x0}..{x1} x {y0}..{y1}"
    );
    assert_eq!(crate::app::sidebar_more_nav().len(), 4);
    for (_s, label, _i) in crate::app::sidebar_more_nav() {
        let r = bounds_for(vtc, &format!("more-item-{label}"));
        let h = f32::from(r.size.height);
        assert!(
            (h - more_row_height_px(&t)).abs() < 0.6 && h >= 28.0,
            "narrow item height {h} compact and >=28"
        );
    }
}

#[gpui::test]
fn sidebar_brand_logo_sits_left_of_tessari_chat_label(cx: &mut TestAppContext) {
    let (_view, vtc) = mount(cx);
    let logo = bounds_for(vtc, "sidebar-brand-logo");
    let name = bounds_for(vtc, "sidebar-brand-name");
    let logo_right = f32::from(logo.origin.x) + f32::from(logo.size.width);
    let logo_cy = f32::from(logo.origin.y) + f32::from(logo.size.height) / 2.0;
    let name_cy = f32::from(name.origin.y) + f32::from(name.size.height) / 2.0;
    assert!(
        logo_right <= f32::from(name.origin.x) + 0.5,
        "logo sits to the left of Tessari Chat label (logo right {logo_right}, label left {})",
        f32::from(name.origin.x)
    );
    assert!(
        (logo_cy - name_cy).abs() < 4.0,
        "logo vertically aligned with brand label (logo cy {logo_cy}, label cy {name_cy})"
    );
}
