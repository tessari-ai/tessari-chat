//! Appearance settings screen (`P1-F` inset-grouped sections and visual palette previews).

mod cards;
mod fonts;
mod opacity;

#[cfg(test)]
mod tests;

use gpui::{div, px, Context, IntoElement, ParentElement, Styled};
use gpui_component::v_flex;

use crate::theme::Theme;

use super::RootView;

/// Renders the `Appearance` settings screen as 5 compact inset-grouped sections.
/// Chat text size chips stay inside the first group (top of pane) per existing UX contract.
pub(crate) fn appearance_screen(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    v_flex()
        .w_full()
        .flex()
        .flex_col()
        .gap(px(theme.space_4))
        .child(cards::text_scale_group(this, theme, cx))
        .child(cards::palette_card(theme, cx))
        .child(fonts::font_family_card(this, theme, cx))
        .child(opacity::glass_opacity_card(this, theme, cx))
        .child(cards::accent_card(theme, cx))
        .child(div().h(px(4.0)))
}
