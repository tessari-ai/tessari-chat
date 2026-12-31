//! Design tokens materialized for GPUI (classic presets preserved + Liquid Glass themes).
//! Thin module facade per R-011; implementations live in role files inside `theme/`.

mod color_math;
mod colors;
pub mod fonts;
pub mod glass;
mod model;
mod sync;

#[cfg(test)]
mod glass_tests;

pub use colors::ThemeColors;
pub use fonts::{CodeFontPreset, FontFamilyPreset};
pub use glass::{AccentPreset, GlassTokens, PlateStyle, ThemePalette};
pub use model::Theme;
pub use sync::apply_component_theme;
