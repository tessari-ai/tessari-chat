//! Window test `sidebar_resize_non_drag_keyboard_and_buttons_meet_wcag_2_5_7`.

use super::{bounds_of, find_node_by_label, mount_root, saved_width, shell_width, try_click};
use crate::app::Message;
use gpui::px;

#[gpui::test]
fn sidebar_resize_non_drag_keyboard_and_buttons_meet_wcag_2_5_7(cx: &mut gpui::TestAppContext) {
    let (store, view, vtc) = mount_root(cx);
    vtc.simulate_accessibility_activation();
    vtc.run_until_parked();
    super::draw_now(vtc);
    super::draw_now(vtc);
    assert!(
        vtc.update(|w, _| w.is_a11y_active()),
        "a11y tree must be active after simulation"
    );

    let b_dec = bounds_of(
        vtc,
        "sidebar-width-decrease",
        "non-drag button sidebar-width-decrease must exist",
    );
    let b_inc = bounds_of(
        vtc,
        "sidebar-width-increase",
        "non-drag button sidebar-width-increase must exist",
    );
    let b_rst = bounds_of(
        vtc,
        "sidebar-width-reset",
        "non-drag button sidebar-width-reset must exist",
    );
    for b in [b_dec, b_inc, b_rst] {
        assert!(
            f32::from(b.size.width) >= 24.0 && f32::from(b.size.height) >= 24.0,
            "non-drag button target size must be >=24x24 per WCAG 2.5.8"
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
        Some(220.0),
        "handle min value must be 220"
    );
    assert_eq!(
        hnode.get("max_numeric_value").and_then(|v| v.as_f64()),
        Some(480.0),
        "handle max value must be 480"
    );
    assert_eq!(
        hnode.get("orientation").and_then(|v| v.as_str()),
        Some("Vertical"),
        "handle orientation must be Vertical"
    );
    assert_eq!(
        hnode.get("numeric_value").and_then(|v| v.as_f64()),
        Some(276.0),
        "handle numeric value reflects current width 276"
    );
    for lbl in ["Narrow sidebar", "Widen sidebar", "Reset sidebar width"] {
        let n = find_node_by_label(&val, lbl).expect("non-drag button label in a11y tree");
        assert_eq!(
            n.get("role").and_then(|v| v.as_str()),
            Some("Button"),
            "non-drag control must expose Role::Button"
        );
    }

    // Non-drag button commands (single pointer, no drag) and persistence on commit.
    try_click(vtc, "sidebar-width-decrease", "decrease button clickable");
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 260.0).abs() < 0.01,
        "narrow button click must decrease width by 16"
    );
    assert!(
        (saved_width(&store) - 260.0).abs() < 0.01,
        "button width commit must persist via save_app_settings"
    );

    try_click(vtc, "sidebar-width-increase", "increase button clickable");
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 276.0).abs() < 0.01,
        "widen button click must increase width by 16"
    );

    try_click(
        vtc,
        "sidebar-width-decrease",
        "decrease button clickable again",
    );
    try_click(vtc, "sidebar-width-reset", "reset button clickable");
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 276.0).abs() < 0.01,
        "reset button click must restore 276"
    );
    assert!((saved_width(&store) - 276.0).abs() < 0.01);

    // Lower clamp and RU3 containment at min width 220.
    view.update(vtc, |v, cx| v.dispatch(Message::SetSidebarWidthPx(224), cx));
    vtc.run_until_parked();
    try_click(vtc, "sidebar-width-decrease", "decrease at lower edge");
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 220.0).abs() < 0.01,
        "narrow button must clamp at min 220"
    );
    assert!((shell_width(vtc) - 220.0).abs() < 0.01);

    let shell = bounds_of(vtc, "left-sidebar-shell", "shell at 220");
    for sel in [
        "sidebar-width-decrease",
        "sidebar-width-increase",
        "sidebar-width-reset",
    ] {
        let b = bounds_of(vtc, sel, "non-drag button bounds for containment");
        assert!(f32::from(b.size.width) >= 24.0 && f32::from(b.size.height) >= 24.0);
        assert!(
            b.origin.x >= shell.origin.x
                && b.origin.x + b.size.width <= shell.origin.x + shell.size.width,
            "non-drag buttons must fit inside 220px sidebar shell (RU3)"
        );
    }

    // Keyboard Left/Right on focused handle.
    view.update(vtc, |v, cx| v.dispatch(Message::SetSidebarWidthPx(300), cx));
    vtc.run_until_parked();
    let fh = view.read_with(vtc, |v, _| v.sidebar_handle_focus.clone());
    vtc.update(|window, cx| fh.focus(window, cx));
    vtc.run_until_parked();

    vtc.simulate_keystrokes("left");
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 284.0).abs() < 0.01,
        "Left arrow on handle must decrease width by 16"
    );
    assert!(
        (saved_width(&store) - 284.0).abs() < 0.01,
        "keyboard width step must persist via save_app_settings"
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
    let _ = px(1.0);
}
