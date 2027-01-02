//! Shared elevated, fully opaque and top-most dropdown menu panel surface.

use gpui::{AnyElement, Hsla, IntoElement, Styled};

use crate::theme::Theme;

pub(crate) fn popup_panel_bg(theme: &Theme) -> Hsla {
    theme.colors.surface_overlay
}

/// Wraps a positioned dropdown card so it paints in GPUI's deferred pass above
/// normal siblings and uses an opaque elevated surface with a soft overlay shadow.
pub(crate) fn popup_surface<E: IntoElement + Styled>(card: E, theme: &Theme) -> AnyElement {
    gpui::deferred(card.bg(popup_panel_bg(theme)).shadow_md()).into_any_element()
}

/// Translucent frosted popup background for floating queue and utility panels.
///
/// Alpha floor 0.88 dark / 0.90 light keeps text contrast above WCAG AA 4.5:1.
pub(crate) fn popup_glass_bg(theme: &Theme) -> Hsla {
    let mut bg = theme.colors.surface_overlay;
    bg.a = if theme.palette.is_dark() { 0.88 } else { 0.90 };
    bg
}

/// Wraps a positioned floating panel in GPUI's deferred pass with glass background.
pub(crate) fn glass_popup_surface<E: IntoElement + Styled>(card: E, theme: &Theme) -> AnyElement {
    gpui::deferred(card.bg(popup_glass_bg(theme)).shadow_md()).into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn popup_panel_bg_is_fully_opaque_and_elevated_above_cards() {
        let t = Theme::dark();
        let bg = popup_panel_bg(&t);
        assert!(
            (bg.a - 1.0).abs() < 1e-6,
            "popup background alpha must be 1.0, got {}",
            bg.a
        );
        assert_ne!(
            bg, t.colors.surface_raised,
            "popup overlay must differ from card surface_raised"
        );
        assert_ne!(
            bg, t.colors.surface_base,
            "popup overlay must differ from page surface_base"
        );
    }
}
