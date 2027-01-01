//! Appearance Fonts section: UI font presets, custom family input and code font rows.

use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::h_flex;
use gpui_component::input::Input;

use crate::app::Message;
use crate::theme::{CodeFontPreset, FontFamilyPreset, Theme};
use crate::views::glass::ui_button_style;
use crate::views::glass::{ButtonSize, ButtonVariant};

use super::super::settings::section_card;
use super::super::settings_rows::{chip_cluster, settings_chip, settings_row, settings_rows_list};
use super::super::RootView;

pub(super) fn font_family_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let current = this.state.app_settings.appearance.font_preset;
    let preset_chips: Vec<_> = FontFamilyPreset::presets()
        .into_iter()
        .map(|preset| {
            settings_chip(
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
        })
        .collect();

    let row_ui_font = settings_row(
        "settings-row-ui-font-family",
        "settings-row-label-ui-font-family",
        "UI font family",
        "Applies immediately to interface text outside code blocks.",
        chip_cluster(preset_chips, theme),
        theme,
    );

    let st = ui_button_style(ButtonVariant::Secondary, ButtonSize::Sm, false, theme);
    let custom_control = h_flex()
        .items_center()
        .justify_end()
        .gap(px(theme.space_2))
        .child(
            div()
                .id("appearance-font-family-input-el")
                .debug_selector(|| "appearance-font-family-input".to_string())
                .w(px(240.0))
                .child(
                    Input::new(&this.appearance_font_input)
                        .w(px(236.0))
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
                .h(px(st.height))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(st.radius))
                .border_1()
                .border_color(st.rim)
                .bg(theme.colors.accent)
                .text_color(theme.colors.text_on_accent)
                .text_size(px(13.0))
                .child("Apply")
                .on_click(cx.listener(|this, _event, _window, cx| {
                    let raw = this.appearance_font_input.read(cx).value().to_string();
                    let clean: String = raw.trim().chars().take(80).collect();
                    if !clean.is_empty() {
                        let mut updated = this.state.app_settings.clone();
                        updated.appearance.ui_font_family = clean;
                        updated.appearance.font_preset = FontFamilyPreset::Custom;
                        this.dispatch(Message::AppSettingsChanged(updated), cx);
                    }
                })),
        )
        .into_any_element();

    let row_custom = settings_row(
        "settings-row-custom-ui-font",
        "settings-row-label-custom-ui-font",
        "Custom font name",
        "Exact installed system font family name, then Apply.",
        custom_control,
        theme,
    );

    let code = this.state.app_settings.appearance.code_font;
    let code_chips: Vec<_> = CodeFontPreset::all()
        .into_iter()
        .map(|cf| {
            settings_chip(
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
        })
        .collect();
    let row_code = settings_row(
        "settings-row-code-font-family",
        "settings-row-label-code-font-family",
        "Code font family",
        "Code blocks, diffs and tool output.",
        chip_cluster(code_chips, theme),
        theme,
    );

    section_card("Fonts", theme)
        .child(settings_rows_list(
            vec![row_ui_font, row_custom, row_code],
            theme,
        ))
        .into_any_element()
}
