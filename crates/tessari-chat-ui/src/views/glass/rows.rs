//! Apple iPad inset-grouped row shells and indented hairline separators.

use gpui::{div, px, Div, ParentElement, Styled};

use crate::theme::Theme;

/// Row shell (`44px` min touch height, `12px` icon-label rhythm) for inset-grouped lists.
pub fn glass_settings_row_shell(theme: &Theme) -> Div {
    div()
        .w_full()
        .min_h(px(44.0))
        .flex()
        .items_center()
        .gap(px(12.0))
        .px(px(4.0))
        .py(px(6.0))
        .rounded(px(if theme.is_glass() {
            12.0
        } else {
            theme.radius_interactive
        }))
}

/// Indented `1px` hairline divider between rows inside an iPad inset group (inset starts after icon slot).
pub fn hairline_separator(theme: &Theme, left_indent_px: f32) -> Div {
    let rim = if theme.is_glass() {
        theme.colors.hairline_rim
    } else {
        theme.colors.border
    };
    div().w_full().h(px(1.0)).flex().child(
        div()
            .ml(px(left_indent_px.max(0.0)))
            .flex_1()
            .h(px(1.0))
            .bg(rim),
    )
}
