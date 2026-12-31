//! C02 `glass_theme_tokens` tests: Glass Light/Dark palettes, lime band, WCAG AA and classic parity.

use super::glass::{alpha_over, panel_alpha, rim_alpha, wcag_contrast, AccentPreset, ThemePalette};
use super::{CodeFontPreset, FontFamilyPreset, Theme};
use gpui::{Hsla, Rgba};

/// Independent src-over compositing written directly in test space (never delegates to SUT).
fn local_composite(fg: Hsla, bg: Hsla) -> Hsla {
    let f: Rgba = fg.into();
    let b: Rgba = bg.into();
    let out_a = f.a + b.a * (1.0 - f.a);
    assert!(out_a > 1e-6, "composite alpha positive");
    let r = (f.r * f.a + b.r * b.a * (1.0 - f.a)) / out_a;
    let g = (f.g * f.a + b.g * b.a * (1.0 - f.a)) / out_a;
    let bl = (f.b * f.a + b.b * b.a * (1.0 - f.a)) / out_a;
    Rgba {
        r,
        g,
        b: bl,
        a: out_a,
    }
    .into()
}

fn solid_rgb(r: u8, g: u8, b: u8) -> Hsla {
    Rgba {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a: 1.0,
    }
    .into()
}

fn build(palette: ThemePalette, opacity: u8) -> Theme {
    Theme::from_appearance(
        palette,
        AccentPreset::LiquidBlue,
        opacity,
        FontFamilyPreset::SystemDefault,
        100,
        CodeFontPreset::Menlo,
    )
}

#[test]
fn glass_theme_tokens_light_and_dark_glass_palettes_distinct_and_nonopaque() {
    let dark = build(ThemePalette::GlassDark, 78);
    let light = build(ThemePalette::GlassLight, 78);
    assert!(
        dark.is_glass() && light.is_glass(),
        "both new palettes are glass"
    );
    assert_ne!(
        dark.colors.surface_base, light.colors.surface_base,
        "Glass Dark and Glass Light base surfaces must differ"
    );
    assert_ne!(
        dark.colors.glass_panel, light.colors.glass_panel,
        "Glass Dark and Glass Light glass panel fills must differ"
    );
    for (name, theme) in [("dark", &dark), ("light", &light)] {
        for (tok_name, col) in [
            ("glass_panel", theme.colors.glass_panel),
            ("glass_inner_card", theme.colors.glass_inner_card),
            ("glass_rail", theme.colors.glass_rail),
            ("glass_active_pill", theme.colors.glass_active_pill),
            ("surface_raised", theme.colors.surface_raised),
        ] {
            assert!(
                col.a > 0.1 && col.a <= 0.95,
                "{name} {tok_name} alpha must be in (0.1, 0.95] at default 78%, got {}",
                col.a
            );
        }
        assert!(
            (theme.colors.surface_overlay.a - 1.0).abs() < 1e-6,
            "{name} overlay must stay fully opaque"
        );
        assert_ne!(theme.colors.surface_overlay, theme.colors.surface_raised);
        assert_ne!(theme.colors.surface_overlay, theme.colors.surface_base);
        assert!(theme.glass.panel_radius >= 20.0 && theme.glass.panel_radius <= 24.0);
        assert!(theme.glass.inner_group_radius >= 16.0 && theme.glass.inner_group_radius <= 20.0);
        assert!(theme.glass.rail_radius >= 900.0, "rail capsule full radius");
    }
}

#[test]
fn glass_theme_tokens_brand_lime_band_and_dark_text_on_lime() {
    let dark = build(ThemePalette::GlassDark, 78);
    let lime: Rgba = dark.glass.brand_lime.into();
    let (r, g, b) = (lime.r * 255.0, lime.g * 255.0, lime.b * 255.0);
    assert!(g >= 215.0, "lime G high, got {g}");
    assert!(r >= 165.0 && r <= g, "lime R mid-high and <= G, got {r}");
    assert!(b <= 110.0 && g - b >= 120.0, "lime B low, got {b}");
    assert!(
        (r - 196.0).abs() <= 2.0 && (g - 237.0).abs() <= 2.0 && (b - 79.0).abs() <= 2.0,
        "lime matches measured C01 brand circle rgb(196,237,79), got ({r},{g},{b})"
    );
    let on_lime: Rgba = dark.glass.text_on_lime.into();
    assert!(
        on_lime.r * 255.0 < 45.0 && on_lime.g * 255.0 < 45.0,
        "text on lime is dark"
    );
    assert!(wcag_contrast(dark.glass.text_on_lime, dark.glass.brand_lime) >= 10.0);
    assert_eq!(dark.colors.brand_lime, dark.glass.brand_lime);
    assert_eq!(dark.colors.text_on_lime, dark.glass.text_on_lime);
}

#[test]
fn glass_theme_tokens_wcag_aa_and_non_text_contrast_at_default_over_walls() {
    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        let t = build(palette, 78);
        let scrim_a = t.glass.scrim.a;
        assert!((0.5..1.0).contains(&scrim_a), "scrim alpha in glass band");
        for wall in [solid_rgb(255, 255, 255), solid_rgb(0, 0, 0)] {
            let bg = local_composite(t.glass.scrim, wall);
            for surf in [
                t.colors.glass_panel,
                t.colors.glass_inner_card,
                t.colors.glass_active_pill,
            ] {
                let comp = local_composite(surf, bg);
                let cp = wcag_contrast(comp, t.colors.text_primary);
                let cs = wcag_contrast(comp, t.colors.text_secondary);
                assert!(
                    cp >= 4.5,
                    "{palette:?} primary text contrast {cp} must be >=4.5"
                );
                assert!(
                    cs >= 4.5,
                    "{palette:?} secondary text contrast {cs} must be >=4.5"
                );
            }
            // WCAG 1.4.11 non-text state indicators vs adjacent surface (>=3.0):
            // active pill rim vs glass panel, thumb vs ON switch track, thumb vs OFF switch track.
            let panel_bg = local_composite(t.colors.glass_panel, bg);
            let active_rim = local_composite(t.glass.active_pill_rim, panel_bg);
            assert!(
                wcag_contrast(active_rim, panel_bg) >= 3.0,
                "{palette:?} active pill rim non-text contrast must be >=3.0, got {}",
                wcag_contrast(active_rim, panel_bg)
            );
            let on_track = local_composite(t.glass.switch_on_track, panel_bg);
            assert!(
                wcag_contrast(t.glass.switch_on_thumb, on_track) >= 3.0,
                "{palette:?} ON thumb vs ON track non-text contrast >=3.0"
            );
            let off_track = local_composite(t.glass.switch_off_track, panel_bg);
            assert!(
                wcag_contrast(t.glass.switch_off_thumb, off_track) >= 3.0,
                "{palette:?} OFF thumb vs OFF track non-text contrast >=3.0"
            );
        }
        assert!(
            t.glass.specular_rim.a > t.glass.rim.a,
            "specular rim highlight alpha must exceed base hairline rim alpha"
        );
    }
}

#[test]
fn glass_theme_tokens_existing_classic_palettes_preserved_unchanged() {
    let dark = Theme::dark();
    let light = Theme::light();
    assert!(!dark.is_glass() && !light.is_glass());
    let d_base: Rgba = dark.colors.surface_base.into();
    assert!(
        (d_base.r * 255.0 - 16.0).abs() < 0.5
            && (d_base.g * 255.0 - 17.0).abs() < 0.5
            && (d_base.b * 255.0 - 22.0).abs() < 0.5,
        "classic dark surface_base #101116 untouched"
    );
    let l_base: Rgba = light.colors.surface_base.into();
    assert!(
        (l_base.r * 255.0 - 250.0).abs() < 0.5
            && (l_base.g * 255.0 - 250.0).abs() < 0.5
            && (l_base.b * 255.0 - 247.0).abs() < 0.5,
        "classic light surface_base #FAFAF7 untouched"
    );
    assert!((dark.colors.surface_raised.a - 1.0).abs() < 1e-6);
    assert!((light.colors.surface_raised.a - 1.0).abs() < 1e-6);
    assert!((dark.radius_interactive - 8.0).abs() < 1e-6);
    assert!((dark.radius_card - 12.0).abs() < 1e-6);
    let cd = Theme::from_appearance(
        ThemePalette::ClassicDark,
        AccentPreset::LiquidBlue,
        78,
        FontFamilyPreset::SystemDefault,
        100,
        CodeFontPreset::Menlo,
    );
    assert!(!cd.is_glass());
    assert_eq!(cd.colors.surface_base, dark.colors.surface_base);
    assert_eq!(cd.colors.accent, dark.colors.accent);
}

#[test]
fn glass_theme_tokens_contrast_and_alpha_math_instrument_self_check() {
    let white = solid_rgb(255, 255, 255);
    let black = solid_rgb(0, 0, 0);
    assert!(
        (wcag_contrast(white, black) - 21.0).abs() < 0.02,
        "white/black must be 21:1"
    );
    assert!(
        (wcag_contrast(white, white) - 1.0).abs() < 1e-4,
        "identical colors 1:1"
    );
    let gray777 = solid_rgb(0x77, 0x77, 0x77);
    let ratio = wcag_contrast(gray777, white);
    assert!(
        (ratio - 4.478).abs() < 0.02,
        "known WCAG #777777 on white is ~4.478, got {ratio}"
    );

    let pure_over: Rgba = alpha_over(white, black).into();
    assert!((pure_over.r - 1.0).abs() < 1e-4 && (pure_over.a - 1.0).abs() < 1e-4);
    let half_black: Hsla = Rgba {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.5,
    }
    .into();
    let mixed: Rgba = alpha_over(half_black, white).into();
    assert!(
        (mixed.r - 0.5).abs() < 1e-3 && (mixed.a - 1.0).abs() < 1e-4,
        "50% black over white -> 50% grey alpha 1"
    );

    let mut prev_panel = 0.0f32;
    for p in [25_u8, 40, 55, 70, 78, 85, 100] {
        let a = panel_alpha(p);
        assert!(a.is_finite() && a > 0.0 && a <= 1.0);
        assert!(
            a > prev_panel,
            "panel alpha strictly increases with opacity at {p}"
        );
        prev_panel = a;
    }
    assert!(panel_alpha(78) > 0.1 && panel_alpha(78) <= 0.95);
    assert!(rim_alpha(25) > rim_alpha(78) && rim_alpha(78) > rim_alpha(100));
}
