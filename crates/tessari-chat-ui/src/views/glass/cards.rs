//! Liquid Glass outer cards, iPad inset-grouped inner cards and segmented tracks.

use gpui::{div, px, BoxShadow, Div, Hsla, Rgba, Styled};

use crate::theme::Theme;

/// Pure card surface style tokens consumed by glass card builders.
#[derive(Debug, Clone, Copy)]
pub struct CardStyle {
    pub bg: Hsla,
    pub rim: Hsla,
    pub radius: f32,
}

/// Semantic card tokens (`inner = true` gives Apple iPad inset-grouped sub-card style).
pub fn glass_card_style(theme: &Theme, inner: bool) -> CardStyle {
    let t = theme.colors;
    if !theme.is_glass() {
        return CardStyle {
            bg: t.surface_raised,
            rim: t.border,
            radius: theme.radius_card,
        };
    }
    if inner {
        CardStyle {
            bg: t.glass_inner_card,
            rim: t.hairline_rim,
            radius: theme.glass.inner_group_radius,
        }
    } else {
        CardStyle {
            bg: t.glass_panel,
            rim: t.hairline_rim,
            radius: theme.glass.panel_radius,
        }
    }
}

fn shadow_alpha_color(alpha: f32) -> Hsla {
    Rgba {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: alpha.clamp(0.0, 1.0),
    }
    .into()
}

/// Layered soft ambient elevation shadow + real inset specular rim highlight.
pub fn glass_card_shadows(theme: &Theme) -> Vec<BoxShadow> {
    if !theme.is_glass() {
        return Vec::new();
    }
    let drop_alpha = if theme.palette.is_dark() { 0.30 } else { 0.10 };
    vec![
        BoxShadow::new(px(0.0), px(8.0), shadow_alpha_color(drop_alpha))
            .blur_radius(px(20.0))
            .spread_radius(px(-4.0)),
        BoxShadow::new(px(0.0), px(1.0), theme.colors.specular_rim)
            .blur_radius(px(1.5))
            .inset(),
    ]
}

/// Outer Liquid Glass silhouette (`24–26px` radius, hairline rim, specular inset glow).
pub fn glass_outer_card(theme: &Theme) -> Div {
    let cs = glass_card_style(theme, false);
    let mut card = div()
        .flex()
        .flex_col()
        .w_full()
        .rounded(px(cs.radius))
        .border_1()
        .border_color(cs.rim)
        .bg(cs.bg);
    if theme.is_glass() {
        card = card.shadow(glass_card_shadows(theme));
    }
    card
}

/// Apple iPad inset-grouped rounded glass card (group of rows, indented separators inside).
pub fn glass_group_card(theme: &Theme) -> Div {
    let cs = glass_card_style(theme, true);
    let mut card = div()
        .flex()
        .flex_col()
        .w_full()
        .rounded(px(cs.radius))
        .border_1()
        .border_color(cs.rim)
        .bg(cs.bg)
        .p(px(14.0));
    if theme.is_glass() {
        card = card.shadow(glass_card_shadows(theme));
    }
    card
}

/// Apple-style segmented control track wrapping segment buttons/tabs (does not alter child tokens).
pub fn glass_segmented_track(theme: &Theme) -> Div {
    let mut track = div()
        .flex()
        .items_center()
        .gap(px(4.0))
        .rounded(px(999.0))
        .p(px(3.0))
        .bg(if theme.is_glass() {
            theme.glass.hover_pill
        } else {
            theme.colors.surface_raised
        });
    if theme.is_glass() {
        track = track.border_1().border_color(theme.colors.hairline_rim);
    }
    track
}
