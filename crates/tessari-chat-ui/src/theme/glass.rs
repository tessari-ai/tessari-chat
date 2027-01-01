//! Liquid Glass semantic tokens, theme palettes and accent presets (semantic `Hsla` tokens).

use gpui::Hsla;

use super::color_math::rgba8;
pub use super::color_math::{
    alpha_over, light_panel_alpha, light_rim_alpha, panel_alpha, panel_alpha_for, rim_alpha,
    rim_alpha_for, wcag_contrast, wcag_relative_luminance,
};

/// Minimum glass opacity percent (higher % = more opaque glass).
pub const GLASS_OPACITY_MIN_PCT: u8 = 5;
/// Maximum glass opacity percent.
pub const GLASS_OPACITY_MAX_PCT: u8 = 100;
/// Default glass opacity percent (matches the reference frosted feel).
pub const GLASS_OPACITY_DEFAULT_PCT: u8 = 78;

/// Available theme palettes (two classic presets preserved, two Liquid Glass presets).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemePalette {
    /// Existing opaque dark theme (unchanged).
    ClassicDark,
    /// Existing opaque light theme (unchanged).
    ClassicLight,
    /// Liquid Glass dark theme (default for new installs).
    #[default]
    GlassDark,
    /// Liquid Glass light theme.
    GlassLight,
}

impl ThemePalette {
    /// All four palettes in display order.
    pub fn all() -> [Self; 4] {
        [
            Self::ClassicDark,
            Self::ClassicLight,
            Self::GlassDark,
            Self::GlassLight,
        ]
    }

    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            Self::ClassicDark => "Classic Dark",
            Self::ClassicLight => "Classic Light",
            Self::GlassDark => "Glass Dark",
            Self::GlassLight => "Glass Light",
        }
    }

    /// ASCII slug for selectors and settings keys.
    pub fn slug(self) -> &'static str {
        match self {
            Self::ClassicDark => "classic_dark",
            Self::ClassicLight => "classic_light",
            Self::GlassDark => "glass_dark",
            Self::GlassLight => "glass_light",
        }
    }

    /// Whether this palette uses Liquid Glass material tokens.
    pub fn is_glass(self) -> bool {
        matches!(self, Self::GlassDark | Self::GlassLight)
    }

    /// Whether base surfaces are dark-mode surfaces.
    pub fn is_dark(self) -> bool {
        matches!(self, Self::ClassicDark | Self::GlassDark)
    }
}

/// Accent presets for the 60–30–10 accent (10%) slot (all measured from reference swatches).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccentPreset {
    /// Soft sky blue from S8 swatch (`#80B1EC`) — default Liquid Glass accent.
    #[default]
    LiquidBlue,
    /// Signature measured Glass Lime (`#B9ED2B`).
    GlassLime,
    /// `#48F5C4` Electric Mint from S11 spec label.
    ElectricMint,
    /// Warm yellow swatch from S8 (`#E9BA61`).
    WarmYellow,
    /// Green swatch from S8 (`#6ED19A`).
    Green,
    /// Violet swatch from S8 (`#B69AF5`).
    Violet,
}

impl AccentPreset {
    /// All six presets in display order.
    pub fn all() -> [Self; 6] {
        [
            Self::LiquidBlue,
            Self::GlassLime,
            Self::ElectricMint,
            Self::WarmYellow,
            Self::Green,
            Self::Violet,
        ]
    }

    /// Display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::LiquidBlue => "Liquid Blue",
            Self::GlassLime => "Glass Lime",
            Self::ElectricMint => "Electric Mint",
            Self::WarmYellow => "Warm Yellow",
            Self::Green => "Green",
            Self::Violet => "Violet",
        }
    }

    /// ASCII slug for element ids and debug selectors.
    pub fn slug(self) -> &'static str {
        match self {
            Self::LiquidBlue => "liquid_blue",
            Self::GlassLime => "glass_lime",
            Self::ElectricMint => "electric_mint",
            Self::WarmYellow => "warm_yellow",
            Self::Green => "green",
            Self::Violet => "violet",
        }
    }

    /// sRGB primitive coordinates from reference swatch measurements.
    pub fn rgb(self) -> (u8, u8, u8) {
        match self {
            Self::LiquidBlue => (0x80, 0xB1, 0xEC),
            Self::GlassLime => (0xB9, 0xED, 0x2B),
            Self::ElectricMint => (0x48, 0xF5, 0xC4),
            Self::WarmYellow => (0xE9, 0xBA, 0x61),
            Self::Green => (0x6E, 0xD1, 0x9A),
            Self::Violet => (0xB6, 0x9A, 0xF5),
        }
    }

    /// Parse slug back into a preset.
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::all().into_iter().find(|p| p.slug() == slug)
    }
}

/// Clamped glass opacity percent in the supported `[25, 100]` range.
pub fn clamp_opacity_pct(pct: u8) -> u8 {
    pct.clamp(GLASS_OPACITY_MIN_PCT, GLASS_OPACITY_MAX_PCT)
}

/// Glass material tokens and geometry tokens for one palette + settings snapshot.
#[derive(Debug, Clone, Copy)]
pub struct GlassTokens {
    pub panel_radius: f32,
    pub liquid_outer_radius: f32,
    pub inner_group_radius: f32,
    pub pill_radius: f32,
    pub rail_radius: f32,
    pub kbd_chip_radius: f32,
    pub circle_control_radius: f32,
    pub composer_backing_radius: f32,
    pub model_backing_radius: f32,
    pub panel: Hsla,
    pub inner_card: Hsla,
    pub rail: Hsla,
    pub active_pill: Hsla,
    pub active_pill_rim: Hsla,
    pub hover_pill: Hsla,
    pub tooltip: Hsla,
    pub tooltip_text: Hsla,
    pub scrim: Hsla,
    pub rim: Hsla,
    pub specular_rim: Hsla,
    pub brand_lime: Hsla,
    pub text_on_lime: Hsla,
    pub accent: Hsla,
    pub text_on_accent: Hsla,
    pub switch_on_track: Hsla,
    pub switch_on_thumb: Hsla,
    pub switch_off_track: Hsla,
    pub switch_off_thumb: Hsla,
    pub opacity_pct: u8,
    pub base_share_target: u8,
    pub slate_share_target: u8,
    pub accent_share_target: u8,
}

impl GlassTokens {
    /// Builds glass tokens for a palette/accent/opacity combination.
    pub fn for_params(palette: ThemePalette, accent_preset: AccentPreset, opacity_pct: u8) -> Self {
        let opacity = clamp_opacity_pct(opacity_pct);
        let pa = panel_alpha(opacity);
        let ra = rim_alpha(opacity);
        let (ar, ag, ab) = accent_preset.rgb();
        let accent = rgba8(ar, ag, ab, 1.0);
        let text_on_accent = rgba8(0x10, 0x15, 0x18, 1.0);
        let brand_lime = rgba8(0xC4, 0xED, 0x4F, 1.0);
        let text_on_lime = rgba8(0x10, 0x15, 0x07, 1.0);
        let switch_on_thumb = rgba8(0x10, 0x15, 0x07, 1.0);
        if palette.is_dark() {
            Self {
                panel_radius: 21.0,
                liquid_outer_radius: 23.0,
                inner_group_radius: 16.0,
                pill_radius: 999.0,
                rail_radius: 999.0,
                kbd_chip_radius: 6.0,
                circle_control_radius: 999.0,
                composer_backing_radius: 20.0,
                model_backing_radius: 15.0,
                panel: rgba8(0x16, 0x20, 0x31, pa),
                inner_card: rgba8(0x10, 0x18, 0x24, (pa + 0.10).min(0.92)),
                rail: rgba8(0x16, 0x20, 0x31, (0.16 + 0.24 * pa).max(0.28)),
                active_pill: rgba8(0x26, 0x35, 0x50, (pa + 0.08).min(0.95)),
                active_pill_rim: rgba8(0xEE, 0xF4, 0xFF, (ra * 2.0).clamp(0.50, 0.85)),
                hover_pill: rgba8(0x1C, 0x28, 0x3D, (pa - 0.08).clamp(0.36, 0.90)),
                tooltip: rgba8(0xF2, 0xF4, 0xF8, 0.94),
                tooltip_text: rgba8(0x17, 0x1D, 0x29, 1.0),
                scrim: rgba8(0x0B, 0x12, 0x20, 0.58),
                rim: rgba8(0xD8, 0xE4, 0xF8, ra),
                specular_rim: rgba8(0xEE, 0xF4, 0xFF, (ra + 0.05).clamp(0.12, 0.20)),
                brand_lime,
                text_on_lime,
                accent,
                text_on_accent,
                switch_on_track: accent,
                switch_on_thumb,
                switch_off_track: rgba8(0x2A, 0x31, 0x40, 0.92),
                switch_off_thumb: rgba8(0xFF, 0xFF, 0xFF, 1.0),
                opacity_pct: opacity,
                base_share_target: 60,
                slate_share_target: 30,
                accent_share_target: 10,
            }
        } else {
            let pa = super::color_math::light_panel_alpha(opacity);
            let ra = super::color_math::light_rim_alpha(opacity);
            Self {
                panel_radius: 21.0,
                liquid_outer_radius: 23.0,
                inner_group_radius: 16.0,
                pill_radius: 999.0,
                rail_radius: 999.0,
                kbd_chip_radius: 6.0,
                circle_control_radius: 999.0,
                composer_backing_radius: 20.0,
                model_backing_radius: 15.0,
                panel: rgba8(0xF6, 0xF5, 0xF0, pa),
                inner_card: rgba8(0xFF, 0xFF, 0xFF, (pa + 0.045).min(0.95)),
                rail: rgba8(0xF6, 0xF5, 0xF0, (0.40 + 0.50 * pa).min(0.92)),
                active_pill: rgba8(0xFF, 0xFF, 0xFF, (pa + 0.04).min(0.95)),
                active_pill_rim: rgba8(0x3E, 0x4C, 0x64, (ra * 2.2).clamp(0.75, 0.88)),
                hover_pill: rgba8(0xF0, 0xEF, 0xEA, (pa + 0.01).clamp(0.76, 0.95)),
                tooltip: rgba8(0xFF, 0xFF, 0xFF, 0.94),
                tooltip_text: rgba8(0x1B, 0x20, 0x2B, 1.0),
                scrim: rgba8(0xF3, 0xF1, 0xEC, 0.62),
                rim: rgba8(0x1E, 0x29, 0x3B, ra),
                specular_rim: rgba8(0x1E, 0x29, 0x3B, ra * 1.6),
                brand_lime,
                text_on_lime,
                accent,
                text_on_accent,
                switch_on_track: accent,
                switch_on_thumb,
                switch_off_track: rgba8(0x5A, 0x67, 0x7D, 0.95),
                switch_off_thumb: rgba8(0xFF, 0xFF, 0xFF, 1.0),
                opacity_pct: opacity,
                base_share_target: 60,
                slate_share_target: 30,
                accent_share_target: 10,
            }
        }
    }
}

/// Plate tokens for dedicated frosted backing plates (composer / active model).
#[derive(Debug, Clone, Copy)]
pub struct PlateStyle {
    pub bg: Hsla,
    pub rim: Hsla,
    pub radius: f32,
    pub shadow_alpha: f32,
}
