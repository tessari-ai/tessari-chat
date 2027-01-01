//! Appearance Text & scale rows, visual Theme palette preview cards and Accent swatches.

use gpui::{
    div, px, AnyElement, Context, FontWeight, Hsla, InteractiveElement, IntoElement, ParentElement,
    Role, SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::Message;
use crate::app_settings::{AppearanceSettings, ChatFontSize};
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::glass::SwatchSpec;

use super::super::settings::{caption, section_card};
use super::super::settings_rows::{chip_cluster, settings_chip, settings_row, settings_rows_list};
use super::super::RootView;

pub(super) fn text_scale_group(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let current_chat = this.state.app_settings.chat_font_size;
    let chat_chips: Vec<_> = ChatFontSize::all()
        .into_iter()
        .map(|size| {
            let slug = size.slug();
            settings_chip(
                cx,
                &format!("appearance-font-{slug}"),
                size.label(),
                current_chat == size,
                theme,
                move |this, cx| {
                    let mut updated = this.state.app_settings.clone();
                    updated.chat_font_size = size;
                    this.dispatch(Message::AppSettingsChanged(updated), cx);
                },
            )
        })
        .collect();
    let chat_row = settings_row(
        "settings-row-chat-text-size",
        "settings-row-label-chat-text-size",
        "Chat text size",
        "Message body text in chats. Changes apply immediately and are saved in app settings.",
        chip_cluster(chat_chips, theme),
        theme,
    );

    let current_scale = this.state.app_settings.appearance.ui_font_scale_pct;
    let scale_chips: Vec<_> = [85_u8, 100, 115, 125]
        .into_iter()
        .map(|pct| {
            settings_chip(
                cx,
                &format!("appearance-scale-{pct}"),
                &format!("{pct}%"),
                current_scale == pct,
                theme,
                move |this, cx| {
                    let mut updated = this.state.app_settings.clone();
                    updated.appearance.ui_font_scale_pct =
                        AppearanceSettings::clamped_scale_value(pct);
                    this.dispatch(Message::AppSettingsChanged(updated), cx);
                },
            )
        })
        .collect();
    let scale_row = settings_row(
        "settings-row-ui-scale",
        "settings-row-label-ui-scale",
        "UI scale",
        "Interface chrome scale — separate from chat text size.",
        chip_cluster(scale_chips, theme),
        theme,
    );

    section_card("Text & scale", theme)
        .child(settings_rows_list(vec![chat_row, scale_row], theme))
        .into_any_element()
}

fn solid(c: Hsla) -> Hsla {
    let r: gpui::Rgba = c.into();
    gpui::Rgba {
        r: r.r,
        g: r.g,
        b: r.b,
        a: 1.0,
    }
    .into()
}

fn palette_preview_tile(
    p: ThemePalette,
    current: ThemePalette,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    let selected = current == p;
    let pc = Theme::from_appearance(
        p,
        AccentPreset::LiquidBlue,
        78,
        FontFamilyPreset::SystemDefault,
        100,
        CodeFontPreset::Menlo,
    )
    .colors;
    let t = theme.colors;
    let slug = p.slug();

    let preview =
        div()
            .debug_selector(move || format!("appearance-palette-preview-{slug}"))
            .w_full()
            .h(px(84.0))
            .rounded(px(8.0))
            .overflow_hidden()
            .border_1()
            .border_color(pc.border)
            .bg(solid(pc.surface_base))
            .flex()
            .flex_col()
            .child(div().w_full().h(px(12.0)).bg(solid(pc.surface_raised)))
            .child(
                h_flex()
                    .flex_1()
                    .w_full()
                    .child(div().w(px(36.0)).h_full().bg(solid(pc.surface_hover)))
                    .child(
                        v_flex()
                            .flex_1()
                            .h_full()
                            .p(px(10.0))
                            .gap(px(7.0))
                            .child(
                                div()
                                    .w(px(78.0))
                                    .h(px(8.0))
                                    .rounded(px(4.0))
                                    .bg(solid(pc.text_primary.opacity(0.28))),
                            )
                            .child(h_flex().w_full().justify_end().child(
                                div().w(px(86.0)).h(px(12.0)).rounded(px(6.0)).bg(pc.accent),
                            ))
                            .child(
                                div()
                                    .w(px(110.0))
                                    .h(px(7.0))
                                    .rounded(px(3.5))
                                    .bg(solid(pc.text_primary.opacity(0.2))),
                            ),
                    ),
            );

    div()
        .id(SharedString::from(format!("appearance-palette-{slug}")))
        .debug_selector(move || format!("appearance-palette-{slug}"))
        .role(Role::Button)
        .aria_label(p.label())
        .cursor_pointer()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .p(px(8.0))
        .rounded(px(14.0))
        .border_1()
        .border_color(if selected { t.accent } else { t.hairline_rim })
        .bg(if selected {
            t.surface_hover
        } else {
            gpui::transparent_black()
        })
        .hover(|s| s.bg(t.surface_hover))
        .active(|s| s.opacity(0.92))
        .child(preview)
        .child({
            let mut lbl_row = h_flex()
                .w_full()
                .justify_center()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .text_size(px(12.5))
                        .font_weight(if selected {
                            FontWeight::BOLD
                        } else {
                            FontWeight::MEDIUM
                        })
                        .text_color(t.text_primary)
                        .child(p.label()),
                );
            if selected {
                lbl_row = lbl_row.child(div().text_size(px(12.0)).text_color(t.accent).child("✓"));
            }
            lbl_row
        })
        .on_click(cx.listener(move |this, _event, _window, cx| {
            let mut updated = this.state.app_settings.clone();
            updated.appearance.theme_palette = p;
            this.dispatch(Message::AppSettingsChanged(updated), cx);
        }))
}

pub(super) fn palette_card(theme: &Theme, cx: &mut Context<RootView>) -> AnyElement {
    let current = theme.palette;
    section_card("Theme", theme)
        .child(caption(
            "Glass Light and Glass Dark with Liquid Glass presets, or the Classic palettes.",
            theme,
        ))
        .child(
            h_flex()
                .w_full()
                .gap(px(theme.space_2))
                .items_start()
                .children(
                    ThemePalette::all()
                        .into_iter()
                        .map(|p| palette_preview_tile(p, current, theme, cx)),
                ),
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
                        .text_size(px(13.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.colors.text_secondary)
                        .child("Active preset"),
                )
                .child(
                    div()
                        .id("appearance-accent-name")
                        .debug_selector(|| "appearance-accent-name".to_string())
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.colors.text_primary)
                        .whitespace_nowrap()
                        .child(active_label),
                ),
        )
        .child(
            h_flex()
                .w_full()
                .flex_wrap()
                .gap(px(theme.space_4))
                .items_center()
                .children(AccentPreset::all().into_iter().map(|preset| {
                    let selected = current_preset_selected(preset);
                    let slug = preset.slug();
                    crate::views::glass::glass_swatch(
                        SwatchSpec {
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

fn accent_hsla(preset: AccentPreset) -> Hsla {
    let (r, g, b) = preset.rgb();
    gpui::Rgba {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a: 1.0,
    }
    .into()
}
