//! Window test `sidebar_resize_keyboard_and_context_menu_non_drag_meet_wcag_without_footer_stepper`.

use super::{bounds_of, find_node_by_label, mount_root, saved_width, try_click};
use crate::app::Message;

#[gpui::test]
fn sidebar_resize_keyboard_and_context_menu_non_drag_meet_wcag_without_footer_stepper(
    cx: &mut gpui::TestAppContext,
) {
    let (store, view, vtc) = mount_root(cx);
    vtc.simulate_accessibility_activation();
    vtc.run_until_parked();
    super::draw_now(vtc);
    super::draw_now(vtc);
    assert!(
        vtc.update(|w, _| w.is_a11y_active()),
        "a11y tree must be active after simulation"
    );

    assert!(
        vtc.debug_bounds("sidebar-width-controls").is_none(),
        "sidebar footer must NOT render `sidebar-width-controls` stepper row (user directive: no +- px controls in footer)"
    );
    for gone in [
        "sidebar-width-decrease",
        "sidebar-width-increase",
        "sidebar-width-reset",
    ] {
        assert!(
            vtc.debug_bounds(gone).is_none(),
            "old footer stepper selector `{gone}` must not render in footer"
        );
    }

    let js = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    let val: serde_json::Value = serde_json::from_str(&js).unwrap_or(serde_json::Value::Null);
    let hnode =
        find_node_by_label(&val, "Sidebar width resize handle").expect("handle a11y node present");
    assert_eq!(
        hnode.get("role").and_then(|v| v.as_str()),
        Some("Splitter"),
        "handle role must be Splitter (ARIA separator)"
    );
    assert_eq!(
        hnode.get("min_numeric_value").and_then(|v| v.as_f64()),
        Some(220.0)
    );
    assert_eq!(
        hnode.get("max_numeric_value").and_then(|v| v.as_f64()),
        Some(480.0)
    );
    assert_eq!(
        hnode.get("orientation").and_then(|v| v.as_str()),
        Some("Vertical"),
        "handle orientation must be Vertical"
    );
    assert_eq!(
        hnode.get("numeric_value").and_then(|v| v.as_f64()),
        Some(276.0)
    );
    for lbl in ["Narrow sidebar", "Widen sidebar", "Reset sidebar width"] {
        assert!(
            find_node_by_label(&val, lbl).is_none(),
            "closed context menu must not expose floating menu item `{lbl}` before opening"
        );
    }

    // Keyboard opens context menu via Enter on focused handle.
    view.update(vtc, |v, cx| v.dispatch(Message::SetSidebarWidthPx(300), cx));
    vtc.run_until_parked();
    let fh = view.read_with(vtc, |v, _| v.sidebar_handle_focus.clone());
    vtc.update(|window, cx| fh.focus(window, cx));
    vtc.run_until_parked();
    vtc.simulate_keystrokes("enter");
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    super::draw_now(vtc);
    assert!(
        vtc.debug_bounds("sidebar-width-context-menu").is_some(),
        "Enter on focused resize handle must open `sidebar-width-context-menu`"
    );

    let js_open = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    let val_open: serde_json::Value =
        serde_json::from_str(&js_open).unwrap_or(serde_json::Value::Null);
    for lbl in ["Narrow sidebar", "Widen sidebar", "Reset sidebar width"] {
        let n =
            find_node_by_label(&val_open, lbl).expect("context menu non-drag action in a11y tree");
        assert_eq!(
            n.get("role").and_then(|v| v.as_str()),
            Some("Button"),
            "context menu action `{lbl}` must expose Role::Button"
        );
    }

    try_click(
        vtc,
        "sidebar-width-menu-narrower",
        "context menu narrower clickable",
    );
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 284.0).abs() < 0.01,
        "context menu Narrower must decrease width from 300 to 284"
    );
    assert!(
        (saved_width(&store) - 284.0).abs() < 0.01,
        "context menu narrower commit must persist via save_app_settings"
    );
    assert!(
        vtc.debug_bounds("sidebar-width-context-menu").is_none(),
        "context menu must close after selecting action"
    );

    vtc.simulate_keystrokes("enter");
    vtc.run_until_parked();
    try_click(
        vtc,
        "sidebar-width-menu-wider",
        "context menu wider clickable",
    );
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 300.0).abs() < 0.01,
        "context menu Wider must increase width from 284 back to 300"
    );

    // Lower clamp and containment inside 220px shell.
    view.update(vtc, |v, cx| v.dispatch(Message::SetSidebarWidthPx(220), cx));
    vtc.run_until_parked();
    vtc.simulate_keystrokes("enter");
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    super::draw_now(vtc);
    let shell = bounds_of(vtc, "left-sidebar-shell", "shell at 220");
    for sel in [
        "sidebar-width-menu-narrower",
        "sidebar-width-menu-wider",
        "sidebar-width-menu-reset",
    ] {
        let b = bounds_of(vtc, sel, "context menu action bounds");
        assert!(
            f32::from(b.size.width) >= 24.0 && f32::from(b.size.height) >= 24.0,
            "WCAG 2.5.8 >=24x24"
        );
        assert!(
            b.origin.x >= shell.origin.x
                && b.origin.x + b.size.width <= shell.origin.x + shell.size.width,
            "context menu item `{sel}` must fit inside 220px sidebar shell"
        );
    }
    try_click(
        vtc,
        "sidebar-width-menu-narrower",
        "narrower at lower clamp",
    );
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 220.0).abs() < 0.01,
        "narrower at 220 must clamp at 220"
    );

    vtc.simulate_keystrokes("enter");
    vtc.run_until_parked();
    try_click(
        vtc,
        "sidebar-width-menu-reset",
        "context menu reset clickable",
    );
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 276.0).abs() < 0.01
            && (saved_width(&store) - 276.0).abs() < 0.01,
        "context menu Reset width must restore and persist 276"
    );

    // Escape closes open menu without changing width.
    vtc.simulate_keystrokes("enter");
    for _ in 0..2 {
        vtc.run_until_parked();
    }
    assert!(
        vtc.debug_bounds("sidebar-width-context-menu").is_some(),
        "menu open before Escape"
    );
    vtc.simulate_keystrokes("escape");
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    super::draw_now(vtc);
    assert!(
        vtc.debug_bounds("sidebar-width-context-menu").is_none(),
        "Escape must close open context menu"
    );
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 276.0).abs() < 0.01,
        "Escape closing menu must not change width"
    );

    // Keyboard Left/Right on focused handle (preserved contract).
    view.update(vtc, |v, cx| v.dispatch(Message::SetSidebarWidthPx(300), cx));
    vtc.run_until_parked();
    let fh2 = view.read_with(vtc, |v, _| v.sidebar_handle_focus.clone());
    vtc.update(|window, cx| fh2.focus(window, cx));
    vtc.run_until_parked();
    vtc.simulate_keystrokes("left");
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 284.0).abs() < 0.01
            && (saved_width(&store) - 284.0).abs() < 0.01,
        "Left arrow on handle must decrease width by 16 and persist"
    );
    vtc.simulate_keystrokes("right");
    vtc.run_until_parked();
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 300.0).abs() < 0.01,
        "Right arrow on handle must increase width by 16"
    );
    view.update(vtc, |v, cx| v.dispatch(Message::SetSidebarWidthPx(220), cx));
    vtc.run_until_parked();
    vtc.simulate_keystrokes("left");
    vtc.run_until_parked();
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 220.0).abs() < 0.01,
        "Left arrow at min 220 must stay clamped at 220"
    );
}
