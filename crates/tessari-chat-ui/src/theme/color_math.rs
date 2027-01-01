//! Pure WCAG 2.1 luminance/contrast, glass alpha curves and alpha compositing math.

use gpui::{Hsla, Rgba};

use super::glass::{clamp_opacity_pct, ThemePalette, GLASS_OPACITY_MAX_PCT};

/// Panel glass alpha derived monotonically from user opacity percent (`0.20 + 0.60*p`, bounded).
pub fn panel_alpha(pct: u8) -> f32 {
    let p = clamp_opacity_pct(pct);
    if p <= 25 {
        0.08 + (f32::from(p) - 5.0) * 0.0135
    } else {
        (0.20 + 0.60 * (f32::from(p) / 100.0)).clamp(0.15, 0.95)
    }
}

/// Hairline rim alpha — rises as glass gets clearer (lower opacity setting).
pub fn rim_alpha(pct: u8) -> f32 {
    let p = clamp_opacity_pct(pct);
    let clear_fraction = (f32::from(GLASS_OPACITY_MAX_PCT) - f32::from(p)) / 100.0;
    (0.06 + clear_fraction * 0.04).clamp(0.06, 0.10)
}

/// Light glass panel alpha curve (P1-F: high frosted alpha floor so cards never turn into muddy wallpaper).
pub fn light_panel_alpha(pct: u8) -> f32 {
    let p = f32::from(clamp_opacity_pct(pct));
    (0.72 + 0.23 * (p - 5.0) / 95.0).clamp(0.72, 0.95)
}

/// Light glass rim alpha curve (P1-F: visible hairline alpha, inverse to panel density).
pub fn light_rim_alpha(pct: u8) -> f32 {
    let p = f32::from(clamp_opacity_pct(pct));
    0.10 - 0.022 * (p - 5.0) / 95.0
}

/// Palette-aware panel alpha (`GlassDark` keeps classic `panel_alpha`, `GlassLight` uses light frosted curve).
pub fn panel_alpha_for(palette: ThemePalette, pct: u8) -> f32 {
    match palette {
        ThemePalette::GlassLight => light_panel_alpha(pct),
        _ => panel_alpha(pct),
    }
}

/// Palette-aware rim alpha (`GlassDark` keeps classic `rim_alpha`, `GlassLight` uses light visible rim curve).
pub fn rim_alpha_for(palette: ThemePalette, pct: u8) -> f32 {
    match palette {
        ThemePalette::GlassLight => light_rim_alpha(pct),
        _ => rim_alpha(pct),
    }
}

fn srgb_to_linear(channel: f32) -> f32 {
    let v = channel.clamp(0.0, 1.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// WCAG 2.1 relative luminance (`0.0..=1.0`) of an `Hsla` color.
pub fn wcag_relative_luminance(c: Hsla) -> f32 {
    let rgb: Rgba = c.into();
    0.2126 * srgb_to_linear(rgb.r) + 0.7152 * srgb_to_linear(rgb.g) + 0.0722 * srgb_to_linear(rgb.b)
}

/// WCAG 2.1 contrast ratio (`1.0..=21.0`, denominator `>=0.05` never zero).
pub fn wcag_contrast(a: Hsla, b: Hsla) -> f32 {
    let la = wcag_relative_luminance(a);
    let lb = wcag_relative_luminance(b);
    let hi = la.max(lb);
    let lo = la.min(lb);
    (hi + 0.05) / (lo + 0.05)
}

/// Source-over alpha compositing of `fg` onto `bg` (returns alpha-composited `Hsla`).
pub fn alpha_over(fg: Hsla, bg: Hsla) -> Hsla {
    let f: Rgba = fg.into();
    let b: Rgba = bg.into();
    let one_minus_fa = 1.0 - f.a.clamp(0.0, 1.0);
    let out_a = f.a.clamp(0.0, 1.0) + b.a.clamp(0.0, 1.0) * one_minus_fa;
    if out_a <= 1e-6 {
        return gpui::transparent_black();
    }
    let r = ((f.r * f.a + b.r * b.a * one_minus_fa) / out_a).clamp(0.0, 1.0);
    let g = ((f.g * f.a + b.g * b.a * one_minus_fa) / out_a).clamp(0.0, 1.0);
    let blue = ((f.b * f.a + b.b * b.a * one_minus_fa) / out_a).clamp(0.0, 1.0);
    Rgba {
        r,
        g,
        b: blue,
        a: out_a.clamp(0.0, 1.0),
    }
    .into()
}

/// Build an `Hsla` from 8-bit sRGB coordinates and alpha without numeric casts.
pub(crate) fn rgba8(red: u8, green: u8, blue: u8, alpha: f32) -> Hsla {
    Rgba {
        r: f32::from(red) / 255.0,
        g: f32::from(green) / 255.0,
        b: f32::from(blue) / 255.0,
        a: alpha.clamp(0.0, 1.0),
    }
    .into()
}
