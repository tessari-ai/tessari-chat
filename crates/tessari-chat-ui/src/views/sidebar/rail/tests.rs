//! C04 `glass_rail_ui` pure and window tests for collapsed Glass rail, tooltips and CTAs.

use std::sync::Arc;

use gpui::{point, px, size, Modifiers, TestAppContext, VisualTestContext};

use super::super::super::test_store::{self, FakeStore};
use crate::app::{AppState, Message, NavSection, RailItemKey};
use crate::views::{ChatStore, RootView};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount_collapsed(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    Arc<FakeStore>,
) {
    let chat = test_store::sample_chat(5);
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(860.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::ToggleSidebarCollapsed, cx);
    });
    for _ in 0..3 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    (view, vtc, store)
}

fn click_sel(vtc: &mut VisualTestContext, selector: &str) {
    draw_now(vtc);
    let b = vtc
        .debug_bounds(sel(selector))
        .unwrap_or_else(|| panic!("selector {selector} expected rendered on rail"));
    vtc.simulate_click(b.center(), Modifiers::default());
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
    let w = (ax1.min(bx1) - ax0.max(bx0)).max(0.0);
    let h = (ay1.min(by1) - ay0.max(by0)).max(0.0);
    w * h
}

#[test]
fn glass_rail_ui_tooltip_label_model_includes_label_and_optional_count() {
    assert_eq!(
        super::rail_tooltip_label(RailItemKey::Monitor, None),
        "Monitor"
    );
    assert_eq!(
        super::rail_tooltip_label(RailItemKey::Monitor, Some(3)),
        "Monitor 3"
    );
    assert_eq!(
        super::rail_tooltip_label(RailItemKey::NewChat, None),
        "New chat"
    );
    assert_eq!(
        super::rail_tooltip_label(RailItemKey::Search, Some(12)),
        "Search 12"
    );
    assert_eq!(super::rail_tooltip_label(RailItemKey::More, None), "More");
}

#[test]
fn glass_rail_ui_hover_reducer_and_collapse_reset_transitions() {
    let mut st = AppState::default();
    assert_eq!(st.rail_hovered, None, "rail hover starts None");
    st.update(Message::RailHover(Some(RailItemKey::Monitor)));
    assert_eq!(
        st.rail_hovered,
        Some(RailItemKey::Monitor),
        "RailHover(Some(Monitor)) sets hovered key"
    );
    st.update(Message::ToggleSidebarCollapsed);
    assert!(
        st.sidebar_collapsed,
        "ToggleSidebarCollapsed collapses sidebar"
    );
    assert_eq!(
        st.rail_hovered, None,
        "collapsing/expanding sidebar clears stale rail hover tooltip state"
    );
    st.update(Message::RailHover(Some(RailItemKey::Library)));
    assert_eq!(st.rail_hovered, Some(RailItemKey::Library));
    st.update(Message::RailHover(None));
    assert_eq!(st.rail_hovered, None, "RailHover(None) clears hover");
}

#[test]
fn glass_rail_ui_capsule_bounds_ratio_and_expand_back_click() {
    let mut cx = TestAppContext::single();
    let (_view, vtc, _store) = mount_collapsed(&mut cx);
    draw_now(vtc);
    let cap = vtc
        .debug_bounds("glass-rail-capsule")
        .expect("glass-rail-capsule bounds present");
    let cw = f32::from(cap.size.width);
    let ch = f32::from(cap.size.height);
    assert!(
        (50.0..=62.0).contains(&cw),
        "rail capsule width in S7 measured band (~58px), got {cw}"
    );
    assert!(
        ch / cw > 4.0,
        "rail capsule height >> width ratio > 4.0, got height {ch} width {cw}"
    );

    assert!(
        vtc.debug_bounds("rail-brand-logo").is_some(),
        "rail top logo badge present"
    );
    assert!(
        vtc.debug_bounds("rail-more").is_some(),
        "rail More item button present for More reachability"
    );

    click_sel(vtc, "topbar-left-sidebar-toggle");
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("sidebar-search-pill").is_some(),
        "expand `>` returns full expanded sidebar"
    );
    assert!(
        vtc.debug_bounds("glass-rail-capsule").is_none(),
        "rail capsule gone after expanding back"
    );
}

#[test]
fn glass_rail_ui_hover_shows_light_tooltip_without_row_overlap_and_hides_on_leave() {
    let mut cx = TestAppContext::single();
    let (_view, vtc, _store) = mount_collapsed(&mut cx);
    draw_now(vtc);
    let chip = vtc
        .debug_bounds("rail-nav-Monitor")
        .expect("rail-nav-Monitor chip bounds");
    assert!(
        vtc.debug_bounds("rail-tooltip").is_none(),
        "tooltip hidden before hover"
    );

    let center = point(
        px(f32::from(chip.origin.x) + f32::from(chip.size.width) / 2.0),
        px(f32::from(chip.origin.y) + f32::from(chip.size.height) / 2.0),
    );
    vtc.simulate_mouse_move(center, None::<gpui::MouseButton>, Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
        draw_now(vtc);
    }

    let tip = vtc
        .debug_bounds("rail-tooltip")
        .expect("hovering rail chip must render light frosted tooltip pill `rail-tooltip`");
    assert!(
        overlap_area(tip, tip) > 0.0,
        "positive control arm: tooltip overlaps itself > 0"
    );
    assert_eq!(
        overlap_area(tip, chip),
        0.0,
        "tooltip pill must not overlap hovered rail chip row"
    );
    draw_now(vtc);
    let slot = vtc
        .debug_bounds("sidebar-rail-slot")
        .expect("sidebar-rail-slot bounds");
    assert!(
        f32::from(tip.origin.x) >= f32::from(slot.origin.x) + f32::from(slot.size.width) - 1.0,
        "tooltip renders adjacent to the right of the rail slot (never covering rail icons)"
    );

    vtc.simulate_mouse_move(
        point(px(1000.0), px(600.0)),
        None::<gpui::MouseButton>,
        Modifiers::default(),
    );
    for _ in 0..3 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    assert!(
        vtc.debug_bounds("rail-tooltip").is_none(),
        "moving mouse away from rail chip hides tooltip"
    );
}

#[test]
fn glass_rail_ui_primary_cta_new_chat_flow_and_more_menu_reachability() {
    let mut cx = TestAppContext::single();
    let (view, vtc, _store) = mount_collapsed(&mut cx);
    draw_now(vtc);
    let before_ids: Vec<_> =
        view.read_with(vtc, |v, _| v.state.chats.iter().map(|c| c.id()).collect());
    let before_len = before_ids.len();

    assert!(
        vtc.debug_bounds("rail-new-chat").is_some(),
        "rail primary CTA selector `rail-new-chat` exists"
    );
    click_sel(vtc, "rail-new-chat");
    for _ in 0..6 {
        vtc.run_until_parked();
        draw_now(vtc);
    }

    let (after_len, current_opt, nav_now, ids_now) = view.read_with(vtc, |v, _| {
        (
            v.state.chats.len(),
            v.state.current,
            v.state.nav,
            v.state.chats.iter().map(|c| c.id()).collect::<Vec<_>>(),
        )
    });
    assert!(
        after_len > before_len,
        "rail New chat CTA adds a new chat to state (before {before_len}, after {after_len})"
    );
    let cur = current_opt.expect("new chat becomes current selection");
    assert!(
        !before_ids.contains(&cur),
        "selected chat is the newly created chat id, not a previous one"
    );
    assert!(
        ids_now.contains(&cur),
        "current chat id present in chats list"
    );
    assert_eq!(
        nav_now,
        NavSection::Chats,
        "new chat CTA navigates to Chats view"
    );

    click_sel(vtc, "rail-more");
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("sidebar-more-menu").is_some(),
        "clicking rail More makes `sidebar-more-menu` reachable"
    );
    for label in ["Engines", "Skills", "Server", "Providers"] {
        assert!(
            vtc.debug_bounds(sel(&format!("more-item-{label}")))
                .is_some(),
            "More destination {label} reachable from rail"
        );
    }
}
