//! `Theme` value object, classic presets and `from_appearance` builder.

use gpui::{Hsla, Rgba};

use super::color_math::{rgba8, wcag_contrast};
use super::colors::ThemeColors;
use super::fonts::{CodeFontPreset, FontFamilyPreset};
use super::glass::{clamp_opacity_pct, AccentPreset, GlassTokens, ThemePalette};

/// Full theme: colors + glass tokens + typography + density + radius + motion.
/// Stays `Copy` because existing tests and views copy `Theme` by value.
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    /// Semantic colors.
    pub colors: ThemeColors,
    /// Palette identity.
    pub palette: ThemePalette,
    /// Liquid Glass material & radius tokens.
    pub glass: GlassTokens,
    /// Resolved preset font family string (`.SystemUIFont` default; `RootView` substitutes custom string).
    pub font_family: &'static str,
    /// Code/monospace font family string (`Menlo` default).
    pub code_font_family: &'static str,
    /// UI chrome font scale multiplier (`1.0` = 100%).
    pub ui_font_scale: f32,
    /// Design variance dial (0..=100).
    pub design_variance: u8,
    /// Motion intensity dial (0..=100; 0 under reduced motion).
    pub motion_intensity: u8,
    /// Visual density dial (0..=100).
    pub visual_density: u8,
    /// Base spacing unit (px): 4px grid.
    pub space_1: f32,
    /// 2x spacing.
    pub space_2: f32,
    /// 3x spacing.
    pub space_3: f32,
    /// 4x spacing.
    pub space_4: f32,
    /// 6x spacing.
    pub space_6: f32,
    /// 8x spacing.
    pub space_8: f32,
    /// Radius for interactive surfaces.
    pub radius_interactive: f32,
    /// Radius for cards.
    pub radius_card: f32,
    /// Radius for the composer.
    pub radius_composer: f32,
    /// UI transition (ms).
    pub duration_ui_ms: u64,
}

fn rgb(red: u8, green: u8, blue: u8) -> Hsla {
    Rgba {
        r: f32::from(red) / 255.0,
        g: f32::from(green) / 255.0,
        b: f32::from(blue) / 255.0,
        a: 1.0,
    }
    .into()
}

impl Theme {
    /// Dark theme (classic preset — unchanged token values).
    pub fn dark() -> Self {
        Self {
            colors: ThemeColors {
                surface_base: rgb(0x10, 0x11, 0x16),
                surface_raised: rgb(0x17, 0x19, 0x20),
                surface_overlay: rgb(0x24, 0x27, 0x33),
                surface_hover: rgb(0x1e, 0x21, 0x2a),
                border: rgb(0x2a, 0x2d, 0x38),
                text_primary: rgb(0xed, 0xee, 0xf1),
                text_secondary: rgb(0x9a, 0x9e, 0xab),
                accent: rgb(0x6a, 0x67, 0xe8),
                text_on_accent: rgb(0xf7, 0xf7, 0xff),
                success: rgb(0x4c, 0xb3, 0x83),
                warning: rgb(0xd9, 0xa6, 0x4a),
                error: rgb(0xd9, 0x6b, 0x6b),
                glass_panel: rgb(0x17, 0x19, 0x20),
                glass_inner_card: rgb(0x17, 0x19, 0x20),
                glass_rail: rgb(0x17, 0x19, 0x20),
                glass_active_pill: rgb(0x1e, 0x21, 0x2a),
                glass_hover_pill: rgb(0x1e, 0x21, 0x2a),
                glass_tooltip: rgb(0xf2, 0xf4, 0xf8),
                text_on_tooltip: rgb(0x17, 0x1d, 0x29),
                hairline_rim: rgb(0x2a, 0x2d, 0x38),
                specular_rim: rgb(0x4a, 0x4f, 0x62),
                brand_lime: rgb(0xc4, 0xed, 0x4f),
                text_on_lime: rgb(0x10, 0x15, 0x07),
            },
            palette: ThemePalette::ClassicDark,
            glass: GlassTokens::for_params(ThemePalette::ClassicDark, AccentPreset::LiquidBlue, 78),
            font_family: ".SystemUIFont",
            code_font_family: "Menlo",
            ui_font_scale: 1.0,
            design_variance: 30,
            motion_intensity: 20,
            visual_density: 55,
            space_1: 4.0,
            space_2: 8.0,
            space_3: 12.0,
            space_4: 16.0,
            space_6: 24.0,
            space_8: 32.0,
            radius_interactive: 8.0,
            radius_card: 12.0,
            radius_composer: 16.0,
            duration_ui_ms: 144,
        }
    }

    /// Light theme (classic preset — unchanged token values).
    pub fn light() -> Self {
        Self {
            colors: ThemeColors {
                surface_base: rgb(0xfa, 0xfa, 0xf7),
                surface_raised: rgb(0xff, 0xff, 0xff),
                surface_overlay: rgb(0xff, 0xff, 0xff),
                surface_hover: rgb(0xf0, 0xf0, 0xec),
                border: rgb(0xe2, 0xe2, 0xde),
                text_primary: rgb(0x1c, 0x1d, 0x22),
                text_secondary: rgb(0x5f, 0x62, 0x6e),
                accent: rgb(0x55, 0x51, 0xd6),
                text_on_accent: rgb(0xff, 0xff, 0xff),
                success: rgb(0x2e, 0x8f, 0x5f),
                warning: rgb(0xa8, 0x74, 0x1d),
                error: rgb(0xb8, 0x3d, 0x3d),
                ..Self::dark().colors
            },
            palette: ThemePalette::ClassicLight,
            ..Self::dark()
        }
    }

    /// Build theme from user appearance settings (pure constructor, no cached stale state).
    pub fn from_appearance(
        palette: ThemePalette,
        accent_preset: AccentPreset,
        glass_opacity_pct: u8,
        font_preset: FontFamilyPreset,
        ui_font_scale_pct: u8,
        code_font: CodeFontPreset,
    ) -> Self {
        let font_name = if font_preset == FontFamilyPreset::Custom {
            ".SystemUIFont"
        } else {
            font_preset.family_name()
        };
        let scale = f32::from(ui_font_scale_pct.clamp(85, 125)) / 100.0;
        match palette {
            ThemePalette::ClassicDark => Self {
                font_family: font_name,
                code_font_family: code_font.family_name(),
                ui_font_scale: scale,
                ..Self::dark()
            },
            ThemePalette::ClassicLight => Self {
                font_family: font_name,
                code_font_family: code_font.family_name(),
                ui_font_scale: scale,
                ..Self::light()
            },
            ThemePalette::GlassDark | ThemePalette::GlassLight => {
                let g = GlassTokens::for_params(palette, accent_preset, glass_opacity_pct);
                let dark = palette.is_dark();
                let base = if dark {
                    (0x16, 0x20, 0x31)
                } else {
                    (0xF3, 0xF1, 0xEC)
                };
                let overlay = if dark {
                    (0x23, 0x2B, 0x3D)
                } else {
                    (0xFF, 0xFF, 0xFF)
                };
                let (tp, ts, ok, warn, err) = if dark {
                    (
                        (0xF4, 0xF7, 0xFC),
                        (0xCF, 0xD9, 0xEC),
                        (0x4C, 0xB3, 0x83),
                        (0xD9, 0xA6, 0x4A),
                        (0xD9, 0x6B, 0x6B),
                    )
                } else {
                    (
                        (0x1B, 0x20, 0x2B),
                        (0x3B, 0x45, 0x56),
                        (0x2E, 0x8F, 0x5F),
                        (0xA8, 0x74, 0x1D),
                        (0xB8, 0x3D, 0x3D),
                    )
                };
                Self {
                    colors: ThemeColors {
                        surface_base: rgba8(base.0, base.1, base.2, 1.0),
                        surface_raised: g.inner_card,
                        surface_overlay: rgba8(overlay.0, overlay.1, overlay.2, 1.0),
                        surface_hover: g.hover_pill,
                        border: g.rim,
                        text_primary: rgba8(tp.0, tp.1, tp.2, 1.0),
                        text_secondary: rgba8(ts.0, ts.1, ts.2, 1.0),
                        accent: g.accent,
                        text_on_accent: g.text_on_accent,
                        success: rgba8(ok.0, ok.1, ok.2, 1.0),
                        warning: rgba8(warn.0, warn.1, warn.2, 1.0),
                        error: rgba8(err.0, err.1, err.2, 1.0),
                        glass_panel: g.panel,
                        glass_inner_card: g.inner_card,
                        glass_rail: g.rail,
                        glass_active_pill: g.active_pill,
                        glass_hover_pill: g.hover_pill,
                        glass_tooltip: g.tooltip,
                        text_on_tooltip: g.tooltip_text,
                        hairline_rim: g.rim,
                        specular_rim: g.specular_rim,
                        brand_lime: g.brand_lime,
                        text_on_lime: g.text_on_lime,
                    },
                    palette,
                    glass: g,
                    font_family: font_name,
                    code_font_family: code_font.family_name(),
                    ui_font_scale: scale,
                    design_variance: 45,
                    motion_intensity: 30,
                    visual_density: 55,
                    space_1: 4.0,
                    space_2: 8.0,
                    space_3: 12.0,
                    space_4: 16.0,
                    space_6: 24.0,
                    space_8: 32.0,
                    radius_interactive: 9.0,
                    radius_card: g.inner_group_radius,
                    radius_composer: g.composer_backing_radius,
                    duration_ui_ms: 144,
                }
            }
        }
    }

    /// Whether this theme uses Liquid Glass material tokens.
    pub fn is_glass(&self) -> bool {
        self.palette.is_glass()
    }

    /// Applies main canvas background opacity percent (Glass only; Classic themes stay opaque).
    pub fn with_main_bg_opacity(mut self, pct: u8) -> Self {
        if self.is_glass() {
            let alpha = f32::from(pct.min(100)) / 100.0;
            let mut s: gpui::Rgba = self.glass.scrim.into();
            s.a = alpha;
            self.glass.scrim = s.into();
            let mut b: gpui::Rgba = self.colors.surface_base.into();
            b.a = alpha;
            self.colors.surface_base = b.into();
        }
        self
    }

    /// Clamped glass opacity percent recorded on this theme.
    pub fn glass_opacity_pct(&self) -> u8 {
        clamp_opacity_pct(self.glass.opacity_pct)
    }

    /// WCAG contrast helper between two colors (exposed for design token audits).
    pub fn contrast_of(a: Hsla, b: Hsla) -> f32 {
        wcag_contrast(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_and_light_differ_but_share_geometry() {
        let dark = Theme::dark();
        let light = Theme::light();
        assert!(dark.colors.surface_base != light.colors.surface_base);
        assert_eq!(dark.space_4, light.space_4);
        assert_eq!(dark.radius_composer, light.radius_composer);
    }
}
