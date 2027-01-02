//! Non-drag sidebar width controls (WCAG 2.2 `2.5.7` and `2.5.8`).

use gpui::{
    div, px, Context, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};

use crate::theme::Theme;
use crate::views::RootView;

use super::state::SIDEBAR_WIDTH_STEP_PX;

fn ctrl_btn(
    id: &'static str,
    selector: &'static str,
    aria: &'static str,
    label: &'static str,
    wide: bool,
    theme: &Theme,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    let hover_bg = if theme.is_glass() {
        t.glass_hover_pill
    } else {
        t.surface_hover
    };
    let press_bg = t.surface_hover;
    let base = div()
        .id(id)
        .debug_selector(move || selector.to_string())
        .role(Role::Button)
        .aria_label(aria)
        .rounded(px(6.0))
        .flex()
        .items_center()
        .justify_center()
        .text_xs()
        .text_color(t.text_primary)
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .active(move |s| s.bg(press_bg))
        .child(label);
    if wide {
        base.h(px(28.0)).min_w(px(28.0)).px(px(6.0)).flex_none()
    } else {
        base.w(px(28.0)).h(px(28.0)).flex_none()
    }
}

pub(crate) fn sidebar_width_controls(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let width = this.sidebar_width_px();
    let t = theme.colors;
    div()
        .id("sidebar-width-controls")
        .debug_selector(|| "sidebar-width-controls".to_string())
        .w_full()
        .mt(px(6.0))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(4.0))
        .child(
            ctrl_btn(
                "sidebar-width-decrease",
                "sidebar-width-decrease",
                "Narrow sidebar",
                "-",
                false,
                theme,
            )
            .on_click(cx.listener(|this, _event, _window, cx| {
                this.commit_sidebar_width_value(
                    this.sidebar_width_px() - SIDEBAR_WIDTH_STEP_PX,
                    cx,
                );
            })),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_xs()
                .text_color(t.text_secondary)
                .whitespace_nowrap()
                .text_ellipsis()
                .child(format!("{width:.0} px")),
        )
        .child(
            ctrl_btn(
                "sidebar-width-increase",
                "sidebar-width-increase",
                "Widen sidebar",
                "+",
                false,
                theme,
            )
            .on_click(cx.listener(|this, _event, _window, cx| {
                this.commit_sidebar_width_value(
                    this.sidebar_width_px() + SIDEBAR_WIDTH_STEP_PX,
                    cx,
                );
            })),
        )
        .child(
            ctrl_btn(
                "sidebar-width-reset",
                "sidebar-width-reset",
                "Reset sidebar width",
                "Reset",
                true,
                theme,
            )
            .on_click(cx.listener(|this, _event, _window, cx| {
                this.reset_sidebar_width_default(cx);
            })),
        )
        .into_any_element()
}
