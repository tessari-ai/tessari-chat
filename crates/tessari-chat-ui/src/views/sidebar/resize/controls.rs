//! Non-drag sidebar width context menu (WCAG 2.2 `2.5.7` and `2.5.8`, no footer stepper).

use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};

use crate::theme::Theme;
use crate::views::RootView;

use super::state::SIDEBAR_WIDTH_STEP_PX;

fn menu_btn<F>(
    id: &'static str,
    selector: &'static str,
    aria: &'static str,
    label: &'static str,
    theme: &Theme,
    cx: &mut Context<RootView>,
    on_click: F,
) -> gpui::Stateful<gpui::Div>
where
    F: Fn(&mut RootView, &mut Context<RootView>) + 'static,
{
    let t = theme.colors;
    let hover_bg = if theme.is_glass() {
        t.glass_hover_pill
    } else {
        t.surface_hover
    };
    div()
        .id(id)
        .debug_selector(move || selector.to_string())
        .role(Role::Button)
        .aria_label(aria)
        .w_full()
        .h(px(28.0))
        .min_w(px(28.0))
        .px_2()
        .flex()
        .items_center()
        .rounded(px(6.0))
        .cursor_pointer()
        .text_xs()
        .text_color(t.text_primary)
        .child(label)
        .hover(move |s| s.bg(hover_bg))
        .active(move |s| s.bg(hover_bg))
        .on_click(cx.listener(move |this, _ev, _window, cx| {
            on_click(this, cx);
            this.sidebar_width_menu_open = false;
            cx.notify();
        }))
}

pub(crate) fn sidebar_width_context_menu(
    _this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    div()
        .id("sidebar-width-context-menu")
        .debug_selector(|| "sidebar-width-context-menu".to_string())
        .absolute()
        .left(px(10.0))
        .bottom(px(66.0))
        .w(px(180.0))
        .p(px(6.0))
        .rounded(px(10.0))
        .bg(t.surface_overlay)
        .border_1()
        .border_color(t.hairline_rim)
        .shadow_md()
        .flex()
        .flex_col()
        .gap_1()
        .on_mouse_down(
            gpui::MouseButton::Left,
            cx.listener(|_this, _ev, _window, cx| {
                cx.stop_propagation();
            }),
        )
        .child(
            div()
                .px_2()
                .py_1()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Sidebar width"),
        )
        .child(menu_btn(
            "sidebar-width-menu-narrower",
            "sidebar-width-menu-narrower",
            "Narrow sidebar",
            "Narrower",
            theme,
            cx,
            |this, cx| {
                this.commit_sidebar_width_value(
                    this.sidebar_width_px() - SIDEBAR_WIDTH_STEP_PX,
                    cx,
                );
            },
        ))
        .child(menu_btn(
            "sidebar-width-menu-wider",
            "sidebar-width-menu-wider",
            "Widen sidebar",
            "Wider",
            theme,
            cx,
            |this, cx| {
                this.commit_sidebar_width_value(
                    this.sidebar_width_px() + SIDEBAR_WIDTH_STEP_PX,
                    cx,
                );
            },
        ))
        .child(menu_btn(
            "sidebar-width-menu-reset",
            "sidebar-width-menu-reset",
            "Reset sidebar width",
            "Reset width",
            theme,
            cx,
            |this, cx| {
                this.reset_sidebar_width_default(cx);
            },
        ))
        .into_any_element()
}
