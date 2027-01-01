//! Appearance settings screen (Liquid Glass palette, accents, fonts, glass opacity).

mod cards;
mod fonts;
mod opacity;

#[cfg(test)]
mod tests;

use gpui::{div, px, Context, IntoElement, ParentElement, Styled};

use crate::theme::Theme;

use super::RootView;

/// Renders the `Appearance` settings screen as grouped glass cards.
pub(crate) fn appearance_screen(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(px(theme.space_4))
        .child(fonts::chat_text_card(this, theme, cx))
        .child(cards::palette_card(theme, cx))
        .child(fonts::ui_scale_card(this, theme, cx))
        .child(fonts::font_family_card(this, theme, cx))
        .child(opacity::glass_opacity_card(this, theme, cx))
        .child(opacity::main_background_opacity_card(this, theme, cx))
        .child(cards::accent_card(theme, cx))
}
