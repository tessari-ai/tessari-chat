//! Apple HIG glass headers: tracked-style caps section labels, page headers and drill-in back header.

use gpui::{div, px, Context, Div, FontWeight, ParentElement, Styled};

use crate::theme::Theme;
use crate::views::RootView;

use super::controls::glass_circle_button;

/// Caps section header label (`MAIN`, `WORKSPACE`, `PROJECTS`) in muted semibold uppercase.
pub fn glass_caps_label(text: &str, theme: &Theme) -> Div {
    div()
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme.colors.text_secondary)
        .child(text.to_uppercase())
}

/// Apple page header (`bold 20px` title + muted description subtitle).
pub fn glass_page_header(title: &str, subtitle: &str, theme: &Theme) -> Div {
    div()
        .flex()
        .flex_col()
        .w_full()
        .gap(px(4.0))
        .child(
            div()
                .text_xl()
                .font_weight(FontWeight::BOLD)
                .text_color(theme.colors.text_primary)
                .child(title.to_string()),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.colors.text_secondary)
                .child(subtitle.to_string()),
        )
}

/// Drill-in header (S9 pattern): circular Back `<` top-left + bold title + muted subtitle.
pub fn glass_back_header(
    title: &str,
    subtitle: &str,
    back_selector: &str,
    theme: &Theme,
    cx: &mut Context<RootView>,
    on_back: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> Div {
    div()
        .flex()
        .w_full()
        .items_center()
        .gap(px(12.0))
        .child(glass_circle_button(
            back_selector,
            "<",
            "Back",
            true,
            theme,
            cx,
            on_back,
        ))
        .child(
            div()
                .flex()
                .flex_col()
                .min_w_0()
                .flex_1()
                .gap(px(2.0))
                .child(
                    div()
                        .text_base()
                        .font_weight(FontWeight::BOLD)
                        .text_color(theme.colors.text_primary)
                        .child(title.to_string()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.colors.text_secondary)
                        .child(subtitle.to_string()),
                ),
        )
}
