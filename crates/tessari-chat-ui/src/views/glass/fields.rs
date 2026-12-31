//! Mobile/tablet (iOS & iPadOS) style field backings and persistent field labels.

use gpui::{div, px, Div, FontWeight, Hsla, ParentElement, Styled};

use crate::theme::Theme;

/// Pure field style tokens (mobile/tablet ergonomics: 40–44px min touch height, 14px radius).
#[derive(Debug, Clone, Copy)]
pub struct FieldStyle {
    pub bg: Hsla,
    pub rim: Hsla,
    pub radius: f32,
    pub min_height: f32,
    pub horizontal_pad: f32,
    pub vertical_pad: f32,
}

/// Field style from semantic glass tokens; focus brightens the rim without neon.
pub fn field_style(theme: &Theme, focused: bool) -> FieldStyle {
    let t = theme.colors;
    if !theme.is_glass() {
        return FieldStyle {
            bg: t.surface_raised,
            rim: t.border,
            radius: theme.radius_interactive,
            min_height: 32.0,
            horizontal_pad: 8.0,
            vertical_pad: 4.0,
        };
    }
    FieldStyle {
        bg: t.glass_inner_card,
        rim: if focused {
            t.specular_rim
        } else {
            t.hairline_rim
        },
        radius: 14.0,
        min_height: 40.0,
        horizontal_pad: 12.0,
        vertical_pad: 6.0,
    }
}

/// Mobile/tablet filled glass field container wrapping `Input` or `Textarea`.
pub fn glass_field_container(theme: &Theme, focused: bool) -> Div {
    let fs = field_style(theme, focused);
    div()
        .w_full()
        .min_h(px(fs.min_height))
        .rounded(px(fs.radius))
        .border_1()
        .border_color(fs.rim)
        .bg(fs.bg)
        .px(px(fs.horizontal_pad))
        .py(px(fs.vertical_pad))
        .flex()
        .items_center()
}

/// Persistent visible field label above the field (never placeholder-only labels).
pub fn glass_field_label(text: &str, theme: &Theme) -> Div {
    div()
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.colors.text_secondary)
        .child(text.to_string())
}
