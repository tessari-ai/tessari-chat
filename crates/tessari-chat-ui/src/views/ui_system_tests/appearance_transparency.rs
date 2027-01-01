//! TDD guards for adjustable main background opacity, ultra-subtle glass borders
//! and lower glass strength floor (user directives P1D-H).

use crate::app_settings::AppearanceSettings;
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::glass::{glass_card_style, ui_button_style, ButtonSize, ButtonVariant};

fn alpha_of(c: gpui::Hsla) -> f32 {
    let r: gpui::Rgba = c.into();
    r.a
}

#[test]
fn glass_bg_main_background_opacity_setting_adjusts_main_canvas_alpha() {
    let def_json =
        serde_json::to_string(&AppearanceSettings::default()).expect("serialize default");
    let def_val: serde_json::Value = serde_json::from_str(&def_json).expect("parse json");
    assert!(
        def_val.get("main_bg_opacity_pct").is_some(),
        "AppearanceSettings must persist main_bg_opacity_pct field"
    );

    let make = |pct: u8| -> AppearanceSettings {
        let raw = format!("{{\"main_bg_opacity_pct\":{pct}}}");
        serde_json::from_str(&raw).expect("deserialize main bg opacity")
    };

    let t_low = make(0).to_theme();
    let t_high = make(80).to_theme();
    assert!(
        alpha_of(t_low.glass.scrim) < 0.03,
        "0% main opacity must make main background nearly transparent, got scrim alpha {}",
        alpha_of(t_low.glass.scrim)
    );
    assert!(
        alpha_of(t_high.glass.scrim) > 0.70,
        "80% main opacity must give dense main background, got {}",
        alpha_of(t_high.glass.scrim)
    );
    assert!(
        (alpha_of(make(0).to_theme().colors.surface_base) - alpha_of(t_low.glass.scrim)).abs()
            < 0.03,
        "glass surface_base follows main background opacity so panels/canvas agree"
    );

    let classic = AppearanceSettings {
        theme_palette: ThemePalette::ClassicDark,
        ..Default::default()
    };
    assert!(alpha_of(classic.to_theme().colors.surface_base) > 0.99);
}

#[test]
fn glass_bg_passive_borders_are_minimally_visible_and_radius_restrained() {
    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        for pct in [5_u8, 25, 78] {
            let t = Theme::from_appearance(
                palette,
                AccentPreset::LiquidBlue,
                pct,
                FontFamilyPreset::SystemDefault,
                100,
                CodeFontPreset::Menlo,
            );
            let br_a = alpha_of(t.colors.border);
            assert!(
                (0.02..=0.11).contains(&br_a),
                "{palette:?} pct={pct}: border hairline alpha must be barely noticeable (0.02..0.11), got {br_a}"
            );
            let btn_rim_a =
                alpha_of(ui_button_style(ButtonVariant::Secondary, ButtonSize::Sm, false, &t).rim);
            assert!(
                btn_rim_a <= 0.11,
                "unselected glass button rim must be barely noticeable, got {btn_rim_a}"
            );
            let card_rim_a = alpha_of(glass_card_style(&t, true).rim);
            assert!(
                card_rim_a <= 0.11,
                "glass section card rim must be barely noticeable, got {card_rim_a}"
            );
            assert!(
                t.glass.inner_group_radius <= 16.0 && t.radius_interactive <= 9.5,
                "glass inner cards and buttons must use restrained corner radii, got card={} interactive={}",
                t.glass.inner_group_radius,
                t.radius_interactive
            );
            assert!(
                t.glass.inner_group_radius < t.glass.composer_backing_radius
                    && t.glass.composer_backing_radius < t.glass.panel_radius
                    && t.glass.panel_radius < t.glass.liquid_outer_radius,
                "concentric radius nesting still holds"
            );
        }
    }
}

#[test]
fn glass_bg_strength_floor_allows_below_25pct_transparency() {
    assert_eq!(
        AppearanceSettings::clamped_opacity_value(5),
        5,
        "glass strength minimum must allow 5% (clearer than old 25% floor)"
    );
    let t = Theme::from_appearance(
        ThemePalette::GlassDark,
        AccentPreset::LiquidBlue,
        5,
        FontFamilyPreset::SystemDefault,
        100,
        CodeFontPreset::Menlo,
    );
    assert!(
        alpha_of(t.glass.panel) < 0.15,
        "5% glass strength must give genuinely clear glass plate (<0.15 alpha), got {}",
        alpha_of(t.glass.panel)
    );
}
