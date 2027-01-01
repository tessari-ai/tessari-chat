//! Live projection of semantic `Theme` onto `gpui_component::Theme` (no stale component tokens).

use gpui::{px, App, SharedString};
use gpui_component::theme::ThemeMode;

use super::Theme;

/// Push semantic colors, typography and radii into the global `gpui_component` theme.
///
/// Order matters: `Theme::change` is called first ONLY when the light/dark mode actually
/// differs (loading that mode's config once), and `Theme::update` runs afterwards without
/// touching `mode` so `apply_config` never overwrites the edited colors afterwards.
pub fn apply_component_theme(
    theme: &Theme,
    font_family: SharedString,
    base_font_px: f32,
    cx: &mut App,
) {
    let mode = if theme.palette.is_dark() {
        ThemeMode::Dark
    } else {
        ThemeMode::Light
    };
    if !cx.has_global::<gpui_component::Theme>() || gpui_component::Theme::global(cx).mode != mode {
        gpui_component::Theme::change(mode, None, cx);
    }

    let t = theme.colors;
    let component_bg = if theme.is_glass() {
        theme.glass.scrim
    } else {
        t.surface_base
    };
    let accent = t.accent;
    let accent_fg = t.text_on_accent;
    let accent_hover = accent.opacity(0.9);
    let accent_active = accent.opacity(0.8);
    let text_primary = t.text_primary;
    let surface_hover = t.surface_hover;
    let active_fill = if theme.is_glass() {
        t.glass_active_pill
    } else {
        t.surface_hover
    };
    let rim = t.hairline_rim;
    let mono_font: SharedString = SharedString::from(theme.code_font_family);
    let radius = px(if theme.is_glass() {
        12.0
    } else {
        theme.radius_interactive
    });
    let radius_lg = px(theme.radius_card);

    gpui_component::Theme::update(cx, move |gt| {
        gt.font_family = font_family;
        gt.font_size = px(base_font_px);
        gt.mono_font_family = mono_font;
        gt.radius = radius;
        gt.radius_lg = radius_lg;

        gt.colors.background = component_bg;
        gt.colors.foreground = text_primary;
        gt.colors.popover = t.surface_overlay;
        gt.colors.popover_foreground = text_primary;

        gt.colors.primary = accent;
        gt.colors.primary_foreground = accent_fg;
        gt.colors.primary_hover = accent_hover;
        gt.colors.primary_active = accent_active;

        gt.colors.button_primary = accent;
        gt.colors.button_primary_foreground = accent_fg;
        gt.colors.button_primary_hover = accent_hover;
        gt.colors.button_primary_active = accent_active;

        gt.colors.accent = accent;
        gt.colors.accent_foreground = accent_fg;

        gt.colors.secondary = surface_hover;
        gt.colors.secondary_foreground = text_primary;
        gt.colors.secondary_hover = active_fill;
        gt.colors.secondary_active = active_fill;

        gt.colors.button = surface_hover;
        gt.colors.button_foreground = text_primary;
        gt.colors.button_hover = active_fill;
        gt.colors.button_active = active_fill;
        gt.colors.button_secondary = surface_hover;
        gt.colors.button_secondary_foreground = text_primary;
        gt.colors.button_secondary_hover = active_fill;
        gt.colors.button_secondary_active = active_fill;

        gt.colors.muted = surface_hover;
        gt.colors.muted_foreground = t.text_secondary;
        gt.colors.border = rim;
        gt.colors.input = rim;
        gt.colors.ring = accent;
        gt.colors.caret = text_primary;

        gt.colors.switch = accent;
        gt.colors.switch_thumb = accent_fg;

        gt.colors.list = t.surface_overlay;
        gt.colors.list_hover = surface_hover;
        gt.colors.list_active = active_fill;
        gt.colors.list_active_border = rim;

        gt.colors.sidebar = if theme.is_glass() {
            t.glass_rail
        } else {
            t.surface_raised
        };
        gt.colors.sidebar_foreground = text_primary;
        gt.colors.sidebar_border = rim;
        gt.colors.sidebar_accent = active_fill;
        gt.colors.sidebar_primary = accent;
    });
}
