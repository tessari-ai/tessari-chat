//! Design tokens materialized for GPUI (neo-grotesque, airy; see the persisted
//! design artifact). Dark theme is primary; light is first-class.

use gpui::{Hsla, Rgba};

/// Semantic color tokens of one theme.
#[derive(Debug, Clone, Copy)]
pub struct ThemeColors {
    /// App background.
    pub surface_base: Hsla,
    /// Raised surfaces (cards, composer, sidebar items).
    pub surface_raised: Hsla,
    /// Opaque elevated dropdown/overlay panel surface (above cards).
    pub surface_overlay: Hsla,
    /// Hover overlay.
    pub surface_hover: Hsla,
    /// Hairline borders.
    pub border: Hsla,
    /// Primary text.
    pub text_primary: Hsla,
    /// Secondary text.
    pub text_secondary: Hsla,
    /// Accent (brand indigo, muted per VARIANCE=30).
    pub accent: Hsla,
    /// Accent-contrast text (on accent buttons).
    pub text_on_accent: Hsla,
    /// Success semantics.
    pub success: Hsla,
    /// Warning semantics.
    pub warning: Hsla,
    /// Error semantics.
    pub error: Hsla,
}

/// Full theme: colors + density + radius + motion.
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    /// Semantic colors.
    pub colors: ThemeColors,
    /// Base spacing unit (px): 4px grid, airy density.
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
    /// UI transition (ms, eased ease-out-quart).
    pub duration_ui_ms: u64,
}

fn rgb(red: u8, green: u8, blue: u8) -> Hsla {
    Rgba {
        r: red as f32 / 255.0,
        g: green as f32 / 255.0,
        b: blue as f32 / 255.0,
        a: 1.0,
    }
    .into()
}

impl Theme {
    /// Dark theme (primary surface).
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
            },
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

    /// Light theme.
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
            },
            ..Self::dark()
        }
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
