//! Window test `sidebar_resize_handle_drag_clamps_persists_and_double_click_resets`.

use super::{bounds_of, mount_root, plant_sentinel, saved_width, sentinel_intact, shell_width};
use crate::app::Message;
use gpui::{px, Modifiers, MouseButton, MouseDownEvent, MouseExitEvent};

#[gpui::test]
fn sidebar_resize_handle_drag_clamps_persists_and_double_click_resets(
    cx: &mut gpui::TestAppContext,
) {
    let (store, view, vtc) = mount_root(cx);
    let hb0 = bounds_of(
        vtc,
        "sidebar-resize-handle",
        "sidebar-resize-handle must be rendered",
    );
    let start = hb0.center();
    plant_sentinel(&store);

    vtc.simulate_mouse_down(start, MouseButton::Left, Modifiers::default());
    vtc.run_until_parked();
    assert!(
        view.read_with(vtc, |v, _| v.sidebar_drag_active()),
        "mouse down on handle must start sidebar drag"
    );

    let far_right = gpui::point(start.x + px(300.0), start.y);
    vtc.simulate_mouse_move(far_right, Some(MouseButton::Left), Modifiers::default());
    vtc.run_until_parked();
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 480.0).abs() < 0.01,
        "drag +300px must clamp width to 480"
    );
    assert!(
        (shell_width(vtc) - 480.0).abs() < 0.01,
        "rendered left-sidebar-shell must widen to 480px"
    );
    assert!(
        sentinel_intact(&store),
        "drag move must not save settings before release (sentinel intact)"
    );

    vtc.simulate_mouse_up(far_right, MouseButton::Left, Modifiers::default());
    for _ in 0..5 {
        vtc.run_until_parked();
    }
    assert!(
        (saved_width(&store) - 480.0).abs() < 0.01,
        "release must persist clamped width 480 via save_app_settings"
    );
    assert!(
        !sentinel_intact(&store),
        "release save_app_settings must write settings row and replace sentinel"
    );

    let hb1 = bounds_of(vtc, "sidebar-resize-handle", "handle after first drag");
    let p1 = hb1.center();
    vtc.simulate_mouse_down(p1, MouseButton::Left, Modifiers::default());
    let left_edge = gpui::point(px(20.0), p1.y);
    vtc.simulate_mouse_move(left_edge, Some(MouseButton::Left), Modifiers::default());
    vtc.run_until_parked();
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 220.0).abs() < 0.01,
        "drag to x=20 must clamp width to 220"
    );
    vtc.simulate_mouse_up(left_edge, MouseButton::Left, Modifiers::default());
    for _ in 0..5 {
        vtc.run_until_parked();
    }
    assert!((saved_width(&store) - 220.0).abs() < 0.01);

    // Cancel via Escape during an active drag must restore drag-start width and not save preview.
    plant_sentinel(&store);
    let hb2 = bounds_of(vtc, "sidebar-resize-handle", "handle before escape cancel");
    let p2 = hb2.center();
    vtc.simulate_mouse_down(p2, MouseButton::Left, Modifiers::default());
    let moved_p2 = gpui::point(p2.x + px(100.0), p2.y);
    vtc.simulate_mouse_move(moved_p2, Some(MouseButton::Left), Modifiers::default());
    vtc.run_until_parked();
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 220.0).abs() > 1.0,
        "drag preview must change width before cancel"
    );
    assert!(
        sentinel_intact(&store),
        "uncommitted drag must not overwrite saved settings (sentinel intact)"
    );
    vtc.simulate_keystrokes("escape");
    vtc.run_until_parked();
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 220.0).abs() < 0.01,
        "Escape cancel must restore drag-start width"
    );
    assert!(
        !view.read_with(vtc, |v, _| v.sidebar_drag_active()),
        "Escape cancel must clear active drag"
    );
    assert!(
        sentinel_intact(&store),
        "Escape cancel must not write settings to FakeStore"
    );

    // Pointer exit cancel path (root on_mouse_exit calls production cancel_sidebar_drag).
    plant_sentinel(&store);
    let hb_exit = bounds_of(
        vtc,
        "sidebar-resize-handle",
        "handle before pointer exit cancel",
    );
    let p_exit = hb_exit.center();
    vtc.simulate_mouse_down(p_exit, MouseButton::Left, Modifiers::default());
    vtc.simulate_mouse_move(
        gpui::point(p_exit.x + px(60.0), p_exit.y),
        Some(MouseButton::Left),
        Modifiers::default(),
    );
    vtc.run_until_parked();
    assert!((view.read_with(vtc, |v, _| v.sidebar_width_px()) - 220.0).abs() > 1.0);
    vtc.simulate_event(MouseExitEvent {
        position: gpui::point(px(5.0), p_exit.y),
        pressed_button: Some(MouseButton::Left),
        modifiers: Modifiers::default(),
    });
    vtc.run_until_parked();
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 220.0).abs() < 0.01,
        "pointer exit cancel must restore drag-start width"
    );
    assert!(!view.read_with(vtc, |v, _| v.sidebar_drag_active()));
    assert!(
        sentinel_intact(&store),
        "pointer exit cancel must not save settings"
    );

    // Typed width message + double-click reset to default 276.
    view.update(vtc, |v, cx| v.dispatch(Message::SetSidebarWidthPx(410), cx));
    for _ in 0..4 {
        vtc.run_until_parked();
    }
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 410.0).abs() < 0.01,
        "SetSidebarWidthPx(410) message must set width to 410"
    );

    let hb3 = bounds_of(vtc, "sidebar-resize-handle", "handle before double click");
    let hc = hb3.center();
    vtc.simulate_event(MouseDownEvent {
        position: hc,
        button: MouseButton::Left,
        modifiers: Modifiers::default(),
        click_count: 2,
        first_mouse: false,
    });
    vtc.simulate_mouse_up(hc, MouseButton::Left, Modifiers::default());
    for _ in 0..5 {
        vtc.run_until_parked();
    }
    assert!(
        (view.read_with(vtc, |v, _| v.sidebar_width_px()) - 276.0).abs() < 0.01,
        "double click on handle must reset width to 276"
    );
    assert!(
        (saved_width(&store) - 276.0).abs() < 0.01,
        "double-click reset must persist 276 via save_app_settings"
    );
    assert!(
        (shell_width(vtc) - 276.0).abs() < 0.01,
        "double-click reset must restore 276px rendered shell width"
    );
}
