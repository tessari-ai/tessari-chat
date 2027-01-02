//! Tests for `AppSettings` persistence defaults and `appearance_settings` contracts.

use super::*;

#[test]
fn empty_json_yields_defaults() {
    let parsed: AppSettings = serde_json::from_str("{}").expect("empty settings parse");
    assert_eq!(parsed, AppSettings::default());
    assert_eq!(parsed.context.compact_threshold_pct, 20);
    assert!(
        !parsed.lsp_diagnostics.enabled,
        "LSP diagnostics default OFF"
    );
    assert!(parsed.lsp_diagnostics.trusted_roots.is_empty());
}

#[test]
fn partial_json_keeps_other_defaults() {
    let parsed: AppSettings = serde_json::from_str(r#"{"system_prompt":"Answer briefly."}"#)
        .expect("partial settings parse");
    assert_eq!(parsed.system_prompt, "Answer briefly.");
    assert_eq!(parsed.context.action, ContextFillAction::ExpandWindow);
    assert_eq!(parsed.defaults.effort, ComposerEffort::High);
}

#[test]
fn models_dir_defaults_empty_and_survives_json_roundtrip() {
    let parsed: AppSettings = serde_json::from_str(r#"{"system_prompt":"hi"}"#)
        .unwrap_or_else(|e| panic!("parse default settings: {e}"));
    assert_eq!(
        parsed.models_dir, "",
        "missing models_dir defaults to empty (default folder)"
    );
    let custom = AppSettings {
        models_dir: "/Volumes/ssd/models".to_string(),
        ..Default::default()
    };
    let encoded = serde_json::to_string(&custom).unwrap_or_else(|e| panic!("encode: {e}"));
    let decoded: AppSettings =
        serde_json::from_str(&encoded).unwrap_or_else(|e| panic!("decode: {e}"));
    assert_eq!(decoded.models_dir, "/Volumes/ssd/models");
    assert_eq!(decoded, custom);
}

#[test]
fn chat_font_size_scale_exact_px_table_and_above_baselines() {
    let presets = [
        ChatFontSize::Small,
        ChatFontSize::Normal,
        ChatFontSize::Large,
        ChatFontSize::ExtraLarge,
    ];
    let baselines = [11.0_f32, 12.0, 14.0, 16.0];
    let got: Vec<f32> = presets.iter().map(|p| p.px()).collect();
    assert_eq!(got, vec![12.0, 14.0, 16.0, 18.0], "font scale preset table");
    for (i, p) in presets.iter().enumerate() {
        assert!(
            p.px() > baselines[i],
            "preset {p:?} must be larger than baseline {}",
            baselines[i]
        );
        if i > 0 {
            assert!(
                p.px() > presets[i - 1].px(),
                "presets must be strictly increasing"
            );
        }
    }
}

// ---- C05 `appearance_settings` ui contracts (>=3 required) ----

#[test]
fn appearance_settings_defaults_and_legacy_json_missing_fields() {
    use crate::theme::{AccentPreset, FontFamilyPreset, ThemePalette};

    let def = AppearanceSettings::default();
    assert_eq!(
        def.theme_palette,
        ThemePalette::GlassDark,
        "default palette Glass Dark"
    );
    assert_eq!(
        def.accent_preset,
        AccentPreset::LiquidBlue,
        "default accent Liquid Blue"
    );
    assert_eq!(def.glass_opacity_pct, 78, "default glass opacity 78%");
    assert_eq!(
        def.font_preset,
        FontFamilyPreset::SystemDefault,
        "default font = system font"
    );
    assert_eq!(
        def.code_font,
        crate::theme::CodeFontPreset::Menlo,
        "default code font Menlo"
    );
    assert_eq!(def.ui_font_scale_pct, 100, "default UI scale 100%");
    assert!(
        def.ui_font_family.is_empty(),
        "custom family buffer empty by default"
    );

    let legacy_json = r#"{"system_prompt":"Answer briefly.","chat_font_size":"large"}"#;
    let legacy: AppSettings = serde_json::from_str(legacy_json)
        .unwrap_or_else(|e| panic!("legacy AppSettings JSON must parse: {e}"));
    assert_eq!(legacy.system_prompt, "Answer briefly.");
    assert_eq!(legacy.chat_font_size, ChatFontSize::Large);
    assert_eq!(
        legacy.appearance,
        AppearanceSettings::default(),
        "missing appearance field loads exact defaults"
    );
    assert_eq!(legacy.appearance.glass_opacity_pct, 78);
}

#[test]
fn appearance_settings_clamps_out_of_range_transparency_and_scale() {
    assert_eq!(
        AppearanceSettings::clamped_opacity_value(1),
        5,
        "opacity 1 clamps to min 5"
    );
    assert_eq!(
        AppearanceSettings::clamped_opacity_value(250),
        100,
        "opacity 250 clamps to max 100"
    );
    assert_eq!(
        AppearanceSettings::clamped_opacity_value(78),
        78,
        "in-range opacity preserved"
    );
    assert_eq!(
        AppearanceSettings::clamped_scale_value(10),
        85,
        "scale 10 clamps to min 85"
    );
    assert_eq!(
        AppearanceSettings::clamped_scale_value(250),
        125,
        "scale 250 clamps to max 125"
    );

    let low: AppearanceSettings =
        serde_json::from_str(r#"{"glass_opacity_pct":5,"ui_font_scale_pct":10}"#)
            .unwrap_or_else(|e| panic!("parse low opacity: {e}"));
    assert_eq!(
        low.glass_opacity_pct, 5,
        "deserialized low opacity keeps 5 with new floor 5"
    );
    assert_eq!(
        low.ui_font_scale_pct, 85,
        "deserialized low scale clamped to 85"
    );

    let high: AppearanceSettings =
        serde_json::from_str(r#"{"glass_opacity_pct":240,"ui_font_scale_pct":240}"#)
            .unwrap_or_else(|e| panic!("parse high opacity: {e}"));
    assert_eq!(
        high.glass_opacity_pct, 100,
        "deserialized high opacity clamped to 100"
    );
    assert_eq!(
        high.ui_font_scale_pct, 125,
        "deserialized high scale clamped to 125"
    );
}

#[test]
fn appearance_settings_serialization_round_trip_preserves_all_fields() {
    use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, ThemePalette};
    let custom_app = AppearanceSettings {
        theme_palette: ThemePalette::GlassLight,
        accent_preset: AccentPreset::ElectricMint,
        glass_opacity_pct: 64,
        main_bg_opacity_pct: 42,
        font_preset: FontFamilyPreset::Inter,
        ui_font_family: String::new(),
        code_font: CodeFontPreset::Monaco,
        ui_font_scale_pct: 115,
        sidebar_width_px: 276.0,
    };
    let s = AppSettings {
        appearance: custom_app.clone(),
        ..Default::default()
    };
    let encoded = serde_json::to_string(&s).unwrap_or_else(|e| panic!("encode appearance: {e}"));
    let decoded: AppSettings =
        serde_json::from_str(&encoded).unwrap_or_else(|e| panic!("decode appearance: {e}"));
    assert_eq!(
        decoded.appearance, custom_app,
        "all appearance fields round-trip identically"
    );
    assert_eq!(
        decoded, s,
        "whole AppSettings row round-trips with appearance"
    );
}

#[test]
fn appearance_settings_resolved_font_family_and_to_theme_tokens() {
    use crate::theme::{AccentPreset, FontFamilyPreset, ThemePalette};
    let def = AppearanceSettings::default();
    assert_eq!(
        def.resolved_font_family(),
        ".SystemUIFont",
        "default resolved family is system UI font"
    );
    assert_eq!(
        def.to_theme().palette,
        ThemePalette::GlassDark,
        "default appearance theme is Glass Dark"
    );

    let custom_sans = AppearanceSettings {
        font_preset: FontFamilyPreset::Custom,
        ui_font_family: "Inter Display".to_string(),
        theme_palette: ThemePalette::GlassLight,
        glass_opacity_pct: 64,
        ..Default::default()
    };
    assert_eq!(
        custom_sans.resolved_font_family(),
        "Inter Display",
        "custom family string resolved"
    );
    assert_eq!(custom_sans.to_theme().palette, ThemePalette::GlassLight);
    assert!(
        (custom_sans.to_theme().glass.panel.a
            - crate::theme::glass::panel_alpha_for(custom_sans.theme_palette, 64))
        .abs()
            < 1e-5,
        "theme glass alpha uses opacity setting"
    );

    let blank_custom = AppearanceSettings {
        font_preset: FontFamilyPreset::Custom,
        ui_font_family: "   ".to_string(),
        ..Default::default()
    };
    assert_eq!(
        blank_custom.resolved_font_family(),
        ".SystemUIFont",
        "blank custom string falls back to system font"
    );

    let inter = AppearanceSettings {
        font_preset: FontFamilyPreset::Inter,
        ..Default::default()
    };
    assert_eq!(
        inter.resolved_font_family(),
        "Inter",
        "preset family name resolved"
    );
    assert_eq!(
        accent_default_check(),
        AccentPreset::LiquidBlue,
        "accent preset default constant sanity"
    );
}

fn accent_default_check() -> crate::theme::AccentPreset {
    crate::theme::AccentPreset::default()
}

#[test]
fn appearance_settings_palette_and_accent_serde_slugs_match() {
    use crate::theme::{AccentPreset, ThemePalette};
    for p in ThemePalette::all() {
        let ser = serde_json::to_value(p).unwrap_or_else(|e| panic!("serialize palette: {e}"));
        assert_eq!(
            ser.as_str(),
            Some(p.slug()),
            "palette serde tag matches slug"
        );
        let de: ThemePalette =
            serde_json::from_value(ser).unwrap_or_else(|e| panic!("deserialize palette: {e}"));
        assert_eq!(de, p);
    }
    for a in AccentPreset::all() {
        let ser = serde_json::to_value(a).unwrap_or_else(|e| panic!("serialize accent: {e}"));
        assert_eq!(
            ser.as_str(),
            Some(a.slug()),
            "accent serde tag matches slug"
        );
        let de: AccentPreset =
            serde_json::from_value(ser).unwrap_or_else(|e| panic!("deserialize accent: {e}"));
        assert_eq!(de, a);
    }
}
