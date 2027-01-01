//! Appearance Font family (presets + free text) and Font sizes (chat + UI scale) cards.

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::input::Input;
use gpui_component::{h_flex, v_flex};

use crate::app::Message;
use crate::app_settings::{AppearanceSettings, ChatFontSize};
use crate::theme::{CodeFontPreset, FontFamilyPreset, Theme};

use super::super::settings::{caption, section_card};
use super::super::RootView;
use super::cards::option_chip;

pub(super) fn font_family_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let current = this.state.app_settings.appearance.font_preset;
    let presets = FontFamilyPreset::presets();
    let mut rows = v_flex().w_full().gap(px(theme.space_2));
    for chunk in presets.chunks(4) {
        rows = rows.child(h_flex().gap(px(theme.space_2)).items_center().children(
            chunk.iter().map(|p_ref| {
                let preset = *p_ref;
                option_chip(
                    cx,
                    &format!("appearance-font-preset-{}", preset.slug()),
                    preset.label(),
                    current == preset,
                    theme,
                    move |this, cx| {
                        let mut updated = this.state.app_settings.clone();
                        updated.appearance.font_preset = preset;
                        this.dispatch(Message::AppSettingsChanged(updated), cx);
                    },
                )
            }),
        ));
    }
    let code = this.state.app_settings.appearance.code_font;
    section_card("Font family", theme)
        .child(caption(
            "UI font family (applies immediately to interface text)",
            theme,
        ))
        .child(rows)
        .child(caption("Custom UI font family name", theme))
        .child(
            h_flex()
                .w_full()
                .gap(px(theme.space_2))
                .items_center()
                .child(
                    div()
                        .id("appearance-font-family-input-el")
                        .debug_selector(|| "appearance-font-family-input".to_string())
                        .w(px(260.0))
                        .child(
                            Input::new(&this.appearance_font_input)
                                .w(px(250.0))
                                .text_sm(),
                        ),
                )
                .child(
                    div()
                        .id("appearance-font-family-apply")
                        .debug_selector(|| "appearance-font-family-apply".to_string())
                        .role(Role::Button)
                        .aria_label("Apply custom font family")
                        .cursor_pointer()
                        .px_3()
                        .py(px(0.0))
                        .h(px(32.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .rounded(px(theme.radius_interactive))
                        .bg(theme.colors.accent)
                        .text_color(theme.colors.text_on_accent)
                        .text_xs()
                        .child("Apply")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            let raw = this.appearance_font_input.read(cx).value().to_string();
                            let clean: String = raw.trim().chars().take(80).collect();
                            if !clean.is_empty() {
                                let mut updated = this.state.app_settings.clone();
                                updated.appearance.font_preset = FontFamilyPreset::Custom;
                                updated.appearance.ui_font_family = clean;
                                this.dispatch(Message::AppSettingsChanged(updated), cx);
                            }
                        })),
                ),
        )
        .child(caption(
            "Code font family (code blocks and tool output)",
            theme,
        ))
        .child(h_flex().gap(px(theme.space_2)).items_center().children(
            CodeFontPreset::all().into_iter().map(|cf| {
                option_chip(
                    cx,
                    &format!("appearance-code-font-{}", cf.slug()),
                    cf.label(),
                    code == cf,
                    theme,
                    move |this, cx| {
                        let mut updated = this.state.app_settings.clone();
                        updated.appearance.code_font = cf;
                        this.dispatch(Message::AppSettingsChanged(updated), cx);
                    },
                )
            }),
        ))
        .into_any_element()
}

/// Original Chat text-size card kept at its exact top position (backwards-compatible location and selectors).
pub(super) fn chat_text_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let current_chat = this.state.app_settings.chat_font_size;
    let t = theme.colors;
    section_card("Chat", theme)
        .child(caption("Text size", theme))
        .child(h_flex().gap(px(theme.space_2)).items_center().children(
            ChatFontSize::all().into_iter().map(|size| {
                let selected = current_chat == size;
                let slug = size.slug();
                div()
                    .id(SharedString::from(format!("appearance-font-{slug}")))
                    .debug_selector(move || format!("appearance-font-{slug}"))
                    .role(Role::Button)
                    .aria_label(size.label())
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
                    .child(size.label())
                    .on_click(cx.listener(move |this, _event, _window, cx| {
                        let mut updated = this.state.app_settings.clone();
                        updated.chat_font_size = size;
                        this.dispatch(Message::AppSettingsChanged(updated), cx);
                    }))
            }),
        ))
        .child(div().text_xs().text_color(t.text_secondary).child(
            "Changes apply to message text in chats immediately and are saved in app settings.",
        ))
        .into_any_element()
}

/// Separate UI chrome scale card (never redefines saved chat font size values).
pub(super) fn ui_scale_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let current_scale = this.state.app_settings.appearance.ui_font_scale_pct;
    let scale_options = [85_u8, 100, 115, 125];
    section_card("UI scale", theme)
        .child(caption(
            "UI scale, % (interface chrome scale — separate from chat text size)",
            theme,
        ))
        .child(h_flex().gap(px(theme.space_2)).items_center().children(
            scale_options.into_iter().map(|pct| {
                option_chip(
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
            }),
        ))
        .into_any_element()
}
