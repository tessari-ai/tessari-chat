//! Shared Appearance option chip and Palette + Accent colour cards.

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::h_flex;

use crate::app::Message;
use crate::theme::{AccentPreset, Theme, ThemePalette};

use super::super::settings::section_card;
use super::super::RootView;

pub(super) fn option_chip(
    cx: &mut Context<RootView>,
    selector: &str,
    label: &str,
    selected: bool,
    theme: &Theme,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    let sel = selector.to_string();
    let label_owned = label.to_string();
    div()
        .id(SharedString::from(selector.to_string()))
        .debug_selector(move || sel.clone())
        .role(Role::Button)
        .aria_label(label_owned)
        .cursor_pointer()
        .rounded(px(theme.radius_interactive))
        .px_3()
        .py_1()
        .text_xs()
        .font_weight(if selected {
            FontWeight::BOLD
        } else {
            FontWeight::NORMAL
        })
        .border_1()
        .border_color(if selected { t.accent } else { t.border })
        .bg(if selected { t.accent } else { t.surface_raised })
        .text_color(if selected {
            t.text_on_accent
        } else {
            t.text_primary
        })
        .child(label.to_string())
        .on_click(cx.listener(move |this, _event, _window, cx| {
            action(this, cx);
        }))
}

fn accent_hsla(preset: AccentPreset) -> gpui::Hsla {
    let (r, g, b) = preset.rgb();
    gpui::Rgba {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a: 1.0,
    }
    .into()
}

pub(super) fn palette_card(theme: &Theme, cx: &mut Context<RootView>) -> AnyElement {
    let current = theme.palette;
    section_card("Theme palette", theme)
        .child(super::super::settings::caption("Glass Light and Glass Dark with Liquid Glass presets, or the original Classic palettes.", theme))
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .children(ThemePalette::all().into_iter().map(|p| {
                    option_chip(
                        cx,
                        &format!("appearance-palette-{}", p.slug()),
                        p.label(),
                        current == p,
                        theme,
                        move |this, cx| {
                            let mut updated = this.state.app_settings.clone();
                            updated.appearance.theme_palette = p;
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        },
                    )
                })),
        )
        .into_any_element()
}

pub(super) fn accent_card(theme: &Theme, cx: &mut Context<RootView>) -> AnyElement {
    let current = theme.glass.accent;
    let current_preset_selected = |preset: AccentPreset| accent_hsla(preset) == current;
    let active_label = AccentPreset::all()
        .into_iter()
        .find(|p| current_preset_selected(*p))
        .map(|p| p.label())
        .unwrap_or("Custom");
    section_card("Accent colour", theme)
        .child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.colors.text_primary)
                        .child("Accent colour"),
                )
                .child(
                    div()
                        .id("appearance-accent-name")
                        .debug_selector(|| "appearance-accent-name".to_string())
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.colors.text_secondary)
                        .child(active_label),
                ),
        )
        .child(
            h_flex()
                .w_full()
                .flex_wrap()
                .gap(px(theme.space_2))
                .items_center()
                .children(AccentPreset::all().into_iter().map(|preset| {
                    let selected = current_preset_selected(preset);
                    let slug = preset.slug();
                    crate::views::glass::glass_swatch(
                        crate::views::glass::SwatchSpec {
                            button_selector: &format!("appearance-accent-{slug}"),
                            ring_outer_selector: &format!("appearance-accent-ring-outer-{slug}"),
                            ring_inner_selector: &format!("appearance-accent-ring-inner-{slug}"),
                            color: accent_hsla(preset),
                            label: preset.label(),
                            selected,
                        },
                        theme,
                        cx,
                        move |this, cx| {
                            let mut updated = this.state.app_settings.clone();
                            updated.appearance.accent_preset = preset;
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        },
                    )
                })),
        )
        .into_any_element()
}
