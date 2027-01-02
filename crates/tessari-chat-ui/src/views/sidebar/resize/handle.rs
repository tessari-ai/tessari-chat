//! Right-edge resize handle element for expanded left sidebar.

use gpui::{
    div, px, Context, InteractiveElement, IntoElement, Role, StatefulInteractiveElement, Styled,
};

use crate::app_settings::{SIDEBAR_MAX_PX, SIDEBAR_MIN_PX};
use crate::theme::Theme;
use crate::views::RootView;

pub(crate) fn sidebar_resize_handle(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let width = this.sidebar_width_px();
    let t = theme.colors;
    let hover_bg = if theme.is_glass() {
        t.glass_hover_pill
    } else {
        t.surface_hover
    };
    let bar_bg = if this.sidebar_drag_active() {
        t.accent
    } else {
        gpui::transparent_black()
    };
    div()
        .id("sidebar-resize-handle")
        .debug_selector(|| "sidebar-resize-handle".to_string())
        .role(Role::Splitter)
        .aria_orientation(gpui::Orientation::Vertical)
        .aria_label("Sidebar width resize handle")
        .aria_numeric_value(f64::from(width))
        .aria_min_numeric_value(f64::from(SIDEBAR_MIN_PX))
        .aria_max_numeric_value(f64::from(SIDEBAR_MAX_PX))
        .aria_value(format!("{width:.0} px"))
        .track_focus(&this.sidebar_handle_focus)
        .absolute()
        .right(px(0.0))
        .top(px(44.0))
        .bottom(px(8.0))
        .w(px(8.0))
        .cursor_pointer()
        .bg(bar_bg)
        .hover(move |s| s.bg(hover_bg))
        .on_mouse_down(
            gpui::MouseButton::Left,
            cx.listener(|this, event: &gpui::MouseDownEvent, window, cx| {
                cx.stop_propagation();
                if event.click_count >= 2 {
                    this.reset_sidebar_width_default(cx);
                    return;
                }
                this.begin_sidebar_drag(f32::from(event.position.x), window, cx);
            }),
        )
        .on_mouse_down(
            gpui::MouseButton::Right,
            cx.listener(|this, _event: &gpui::MouseDownEvent, _window, cx| {
                cx.stop_propagation();
                this.sidebar_width_menu_open = true;
                cx.notify();
            }),
        )
        .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, window, cx| {
            if this.handle_resize_key(&event.keystroke.key, window, cx) {
                cx.stop_propagation();
            }
        }))
        .into_any_element()
}
