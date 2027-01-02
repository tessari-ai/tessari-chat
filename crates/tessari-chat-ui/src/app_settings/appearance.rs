//! Appearance settings model (`AppSettings.appearance`): palette, accent preset,
//! font families/scale and glass opacity percentage with safe serde defaults/clamps.

use crate::theme::glass::{clamp_opacity_pct, GLASS_OPACITY_DEFAULT_PCT};
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};

/// UI chrome font scale minimum percent.
pub const UI_SCALE_MIN_PCT: u8 = 85;
/// UI chrome font scale maximum percent.
pub const UI_SCALE_MAX_PCT: u8 = 125;
/// Default main canvas background opacity percent (higher = denser, lower = clearer).
pub const MAIN_BG_OPACITY_DEFAULT_PCT: u8 = 28;
/// Minimum left sidebar width in logical pixels.
pub const SIDEBAR_MIN_PX: f32 = 220.0;
/// Maximum left sidebar width in logical pixels.
pub const SIDEBAR_MAX_PX: f32 = 480.0;
/// Default expanded left sidebar width in logical pixels.
pub const SIDEBAR_DEFAULT_PX: f32 = 276.0;

/// Serde default helper for `AppearanceSettings.sidebar_width_px`.
pub fn default_sidebar_width_px() -> f32 {
    SIDEBAR_DEFAULT_PX
}

/// Clamp sidebar width into `220.0..=480.0` (non-finite falls back to default).
pub fn clamp_sidebar_width_bounds(width_px: f32) -> f32 {
    if !width_px.is_finite() {
        return SIDEBAR_DEFAULT_PX;
    }
    width_px.clamp(SIDEBAR_MIN_PX, SIDEBAR_MAX_PX)
}

/// Persisted appearance preferences (every field filled from defaults when missing).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct AppearanceSettings {
    /// Active theme palette (`Glass Dark` default; classic presets preserved).
    pub theme_palette: ThemePalette,
    /// Accent preset (`Liquid Blue` default).
    pub accent_preset: AccentPreset,
    /// Glass opacity percent (`100%` = denser glass, `25%` = clearer glass).
    pub glass_opacity_pct: u8,
    /// Main canvas background opacity percent (`0` = clear, `100` = solid).
    pub main_bg_opacity_pct: u8,
    /// UI font family preset.
    pub font_preset: FontFamilyPreset,
    /// Custom UI font family text (used when `font_preset == Custom`; `""` = system).
    pub ui_font_family: String,
    /// Code/monospace font preset for code blocks/tool output.
    pub code_font: CodeFontPreset,
    /// UI chrome font scale percent (`100` default; `85..=125` bounds).
    pub ui_font_scale_pct: u8,
    /// Expanded left sidebar width in logical pixels (`220..=480`, `276.0` default).
    pub sidebar_width_px: f32,
}

impl Default for AppearanceSettings {
    fn default() -> Self {
        Self {
            theme_palette: ThemePalette::GlassDark,
            accent_preset: AccentPreset::LiquidBlue,
            glass_opacity_pct: GLASS_OPACITY_DEFAULT_PCT,
            main_bg_opacity_pct: MAIN_BG_OPACITY_DEFAULT_PCT,
            font_preset: FontFamilyPreset::SystemDefault,
            ui_font_family: String::new(),
            code_font: CodeFontPreset::Menlo,
            ui_font_scale_pct: 100,
            sidebar_width_px: default_sidebar_width_px(),
        }
    }
}

/// Serde helper with per-field defaults so partial `appearance` JSON objects load cleanly.
#[derive(serde::Deserialize)]
#[serde(default)]
struct RawAppearanceSettings {
    theme_palette: ThemePalette,
    accent_preset: AccentPreset,
    glass_opacity_pct: u8,
    main_bg_opacity_pct: u8,
    font_preset: FontFamilyPreset,
    ui_font_family: String,
    code_font: CodeFontPreset,
    ui_font_scale_pct: u8,
    #[serde(default = "default_sidebar_width_px")]
    sidebar_width_px: f32,
}

impl Default for RawAppearanceSettings {
    fn default() -> Self {
        let d = AppearanceSettings::default();
        Self {
            theme_palette: d.theme_palette,
            accent_preset: d.accent_preset,
            glass_opacity_pct: d.glass_opacity_pct,
            main_bg_opacity_pct: d.main_bg_opacity_pct,
            font_preset: d.font_preset,
            ui_font_family: d.ui_font_family,
            code_font: d.code_font,
            ui_font_scale_pct: d.ui_font_scale_pct,
            sidebar_width_px: d.sidebar_width_px,
        }
    }
}

impl<'de> serde::Deserialize<'de> for AppearanceSettings {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawAppearanceSettings::deserialize(deserializer)?;
        Ok(Self {
            theme_palette: raw.theme_palette,
            accent_preset: raw.accent_preset,
            glass_opacity_pct: Self::clamped_opacity_value(raw.glass_opacity_pct),
            main_bg_opacity_pct: Self::clamped_main_bg_opacity_value(raw.main_bg_opacity_pct),
            font_preset: raw.font_preset,
            ui_font_family: raw.ui_font_family.chars().take(80).collect(),
            code_font: raw.code_font,
            ui_font_scale_pct: Self::clamped_scale_value(raw.ui_font_scale_pct),
            sidebar_width_px: clamp_sidebar_width_bounds(raw.sidebar_width_px),
        })
    }
}

impl AppearanceSettings {
    /// Clamp glass opacity into `[25, 100]` (bounds from `theme::glass`).
    pub fn clamped_opacity_value(pct: u8) -> u8 {
        clamp_opacity_pct(pct)
    }

    /// Clamp main background opacity into `0..=100`.
    pub fn clamped_main_bg_opacity_value(pct: u8) -> u8 {
        pct.min(100)
    }

    /// Clamp UI font scale into `[85, 125]`.
    pub fn clamped_scale_value(pct: u8) -> u8 {
        pct.clamp(UI_SCALE_MIN_PCT, UI_SCALE_MAX_PCT)
    }

    /// Effective clamped glass opacity percent of this struct.
    pub fn clamped_opacity(&self) -> u8 {
        Self::clamped_opacity_value(self.glass_opacity_pct)
    }

    /// Effective clamped main background opacity percent of this struct.
    pub fn clamped_main_bg_opacity_pct(&self) -> u8 {
        Self::clamped_main_bg_opacity_value(self.main_bg_opacity_pct)
    }

    /// Effective clamped UI font scale percent of this struct.
    pub fn clamped_scale_pct(&self) -> u8 {
        Self::clamped_scale_value(self.ui_font_scale_pct)
    }

    /// Default glass opacity percent constant.
    pub fn default_opacity_pct() -> u8 {
        GLASS_OPACITY_DEFAULT_PCT
    }

    /// Resolved UI font family string (`""` custom falls back to `.SystemUIFont`).
    pub fn resolved_font_family(&self) -> String {
        if self.font_preset == FontFamilyPreset::Custom {
            let trimmed = self.ui_font_family.trim();
            if !trimmed.is_empty() {
                return trimmed.chars().take(80).collect();
            }
            return ".SystemUIFont".to_string();
        }
        self.font_preset.family_name().to_string()
    }

    /// Build the `Theme` value object for these settings (pure, never cached).
    pub fn to_theme(&self) -> Theme {
        Theme::from_appearance(
            self.theme_palette,
            self.accent_preset,
            self.clamped_opacity(),
            self.font_preset,
            self.clamped_scale_pct(),
            self.code_font,
        )
        .with_main_bg_opacity(self.clamped_main_bg_opacity_pct())
    }

    /// `Night mode` switch state: dark palette selected.
    pub fn night_mode_on(&self) -> bool {
        self.theme_palette.is_dark()
    }

    /// Toggle dark/light mode preserving classic vs Glass family.
    pub fn set_night_mode(&mut self, dark: bool) {
        self.theme_palette = match (dark, self.theme_palette) {
            (true, ThemePalette::ClassicLight) => ThemePalette::ClassicDark,
            (true, _) => ThemePalette::GlassDark,
            (false, ThemePalette::ClassicDark) => ThemePalette::ClassicLight,
            (false, _) => ThemePalette::GlassLight,
        };
    }
}
