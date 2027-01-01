//! Pure glass backing plate style builders for composer input and active model block (`C10`).

use gpui::{Hsla, Rgba};

use crate::theme::glass::panel_alpha_for;
use crate::theme::{PlateStyle, Theme};

fn recolor_alpha(color: Hsla, alpha: f32) -> Hsla {
    let r: Rgba = color.into();
    Rgba {
        r: r.r,
        g: r.g,
        b: r.b,
        a: alpha.clamp(0.0, 1.0),
    }
    .into()
}

/// Composer glass backing plate (`~20px` radius, opacity-linked fill alpha, focus-brightened rim).
pub fn composer_plate_style(theme: &Theme, focused: bool) -> PlateStyle {
    if !theme.is_glass() {
        return PlateStyle {
            bg: theme.colors.surface_raised,
            rim: if focused {
                theme.colors.text_secondary
            } else {
                theme.colors.border
            },
            radius: theme.radius_composer,
            shadow_alpha: 0.0,
        };
    }
    let pa = panel_alpha_for(theme.palette, theme.glass.opacity_pct);
    let bg_alpha = if theme.palette.is_dark() {
        (pa + 0.08).clamp(0.30, 0.92)
    } else {
        pa
    };
    PlateStyle {
        bg: recolor_alpha(theme.colors.glass_inner_card, bg_alpha),
        rim: if focused {
            theme.colors.specular_rim
        } else {
            theme.colors.hairline_rim
        },
        radius: theme.glass.composer_backing_radius,
        shadow_alpha: if theme.palette.is_dark() { 0.24 } else { 0.10 },
    }
}

/// Active-model block glass backing plate (`~15px` radius, opacity-linked fill alpha).
pub fn model_plate_style(theme: &Theme) -> PlateStyle {
    if !theme.is_glass() {
        return PlateStyle {
            bg: theme.colors.surface_hover,
            rim: theme.colors.border,
            radius: theme.radius_card,
            shadow_alpha: 0.0,
        };
    }
    let pa = panel_alpha_for(theme.palette, theme.glass.opacity_pct);
    let bg_alpha = if theme.palette.is_dark() {
        (pa + 0.04).clamp(0.30, 0.90)
    } else {
        pa
    };
    PlateStyle {
        bg: recolor_alpha(theme.colors.glass_inner_card, bg_alpha),
        rim: theme.colors.hairline_rim,
        radius: theme.glass.model_backing_radius,
        shadow_alpha: if theme.palette.is_dark() { 0.20 } else { 0.08 },
    }
}
