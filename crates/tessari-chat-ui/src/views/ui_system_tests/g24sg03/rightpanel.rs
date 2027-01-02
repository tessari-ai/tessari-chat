//! T-07 window test: right panel opens on every main route via toggle.

use super::{draw_now, mount_root, try_click};
use crate::app::{Message, NavSection};
use gpui::TestAppContext;

#[gpui::test]
fn right_panel_opens_on_all_main_routes(cx: &mut TestAppContext) {
    let (_store, view, vtc) = mount_root(cx);
    let routes = [
        NavSection::Settings,
        NavSection::Chats,
        NavSection::Library,
        NavSection::ActiveModel,
        NavSection::Monitor,
        NavSection::Media,
        NavSection::Server,
        NavSection::Skills,
    ];
    let non_chat_count = routes.iter().filter(|r| **r != NavSection::Chats).count();
    assert!(
        non_chat_count >= 5,
        "test covers >=5 non-chat main routes, got {non_chat_count}"
    );

    for route in routes {
        view.update(vtc, |v, cx| {
            v.preview_open = false;
            v.dispatch(Message::Nav(route), cx);
        });
        for _ in 0..3 {
            vtc.run_until_parked();
        }
        draw_now(vtc);
        assert!(
            vtc.debug_bounds("preview-panel").is_none(),
            "panel starts closed on route {route:?}"
        );
        assert!(
            try_click(vtc, "preview-panel-toggle-btn"),
            "preview-panel-toggle-btn must be present and clickable on route {route:?}"
        );
        assert!(
            vtc.debug_bounds("preview-panel").is_some(),
            "C03: right panel must open on main route {route:?} (non-Chats routes included)"
        );
        assert!(
            vtc.debug_bounds("workspace-tabs-bar").is_some()
                || vtc.debug_bounds("workspace-tab-files").is_some(),
            "C03: right panel on route {route:?} must contain workspace panel tabs"
        );
        assert!(
            vtc.debug_bounds("workspace-files-pane").is_some(),
            "C03: default Files workspace pane visible on route {route:?}"
        );
    }

    // Switch to Browser and Consoles tabs to ensure all workspace modes stay mounted on non-Chats route
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Media), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        try_click(vtc, "workspace-tab-consoles"),
        "Consoles tab clickable on Media route"
    );
    assert!(
        vtc.debug_bounds("workspace-consoles-pane").is_some(),
        "Consoles workspace pane renders on Media route with right panel open"
    );
}
