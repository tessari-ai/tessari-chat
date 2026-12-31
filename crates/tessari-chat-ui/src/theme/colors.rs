//! Semantic `ThemeColors` struct (classic 12 tokens plus Liquid Glass semantic fields).

use gpui::Hsla;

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
    /// Accent (active accent preset on glass themes; brand indigo on classic).
    pub accent: Hsla,
    /// Accent-contrast text (on accent buttons).
    pub text_on_accent: Hsla,
    /// Success semantics.
    pub success: Hsla,
    /// Warning semantics.
    pub warning: Hsla,
    /// Error semantics.
    pub error: Hsla,
    /// Outer glass panel fill (alpha-derived on glass palettes).
    pub glass_panel: Hsla,
    /// Inner grouped glass sub-card fill.
    pub glass_inner_card: Hsla,
    /// Glass collapsed rail fill.
    pub glass_rail: Hsla,
    /// Active pill glass fill.
    pub glass_active_pill: Hsla,
    /// Hover pill glass fill.
    pub glass_hover_pill: Hsla,
    /// Frosted tooltip glass fill.
    pub glass_tooltip: Hsla,
    /// Text color on frosted tooltip fill.
    pub text_on_tooltip: Hsla,
    /// 1px hairline glass rim.
    pub hairline_rim: Hsla,
    /// Specular top/left glass rim highlight.
    pub specular_rim: Hsla,
    /// Measured brand lime token (`#C4ED4F`).
    pub brand_lime: Hsla,
    /// Dark text/thumb token on brand lime.
    pub text_on_lime: Hsla,
}
