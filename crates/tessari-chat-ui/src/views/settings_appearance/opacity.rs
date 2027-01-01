//! Appearance Glass & background section (Glass strength + Main canvas opacity rows in one group).

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    Stateful, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::Message;
use crate::app_settings::AppearanceSettings;
use crate::theme::Theme;
use crate::views::glass::{ui_button_style, ButtonSize, ButtonVariant};

use super::super::settings::section_card;
use super::super::settings_rows::{settings_chip, settings_row, settings_rows_list};
use super::super::RootView;

fn stepper_btn(
    cx: &mut Context<RootView>,
    selector: &'static str,
    aria: &'static str,
    glyph: &'static str,
    theme: &Theme,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> Stateful<gpui::Div> {
    let st = ui_button_style(ButtonVariant::Secondary, ButtonSize::Sm, false, theme);
    div()
        .id(selector)
        .debug_selector(move || selector.to_string())
        .role(Role::Button)
        .aria_label(aria)
        .cursor_pointer()
        .w(px(32.0))
        .h(px(st.height))
        .rounded(px(st.radius))
        .border_1()
        .border_color(st.rim)
        .bg(st.bg)
        .text_color(st.text)
        .flex()
        .items_center()
        .justify_center()
        .text_size(px(13.0))
        .font_weight(FontWeight::MEDIUM)
        .active(|s| s.opacity(0.85))
        .child(glyph)
        .on_click(cx.listener(move |this, _event, _window, cx| {
            action(this, cx);
        }))
}

fn value_badge(id: &'static str, text: String, theme: &Theme) -> gpui::Div {
    div()
        .debug_selector(move || id.to_string())
        .h(px(30.0))
        .min_w(px(52.0))
        .px(px(10.0))
        .rounded(px(8.0))
        .border_1()
        .border_color(theme.colors.hairline_rim)
        .bg(theme.colors.glass_hover_pill)
        .text_size(px(13.0))
        .font_weight(FontWeight::BOLD)
        .text_color(theme.colors.text_primary)
        .flex()
        .items_center()
        .justify_center()
        .child(text)
}

pub(super) fn glass_opacity_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let current = this.state.app_settings.appearance.glass_opacity_pct;
    let mut glass_ctrl = h_flex().items_center().gap(px(theme.space_2));
    glass_ctrl = glass_ctrl.child(stepper_btn(
        cx,
        "appearance-opacity-dec",
        "Decrease glass opacity by 5 percent",
        "−",
        theme,
        |this, cx| {
            let mut updated = this.state.app_settings.clone();
            let next = updated.appearance.glass_opacity_pct.saturating_sub(5);
            updated.appearance.glass_opacity_pct = AppearanceSettings::clamped_opacity_value(next);
            this.dispatch(Message::AppSettingsChanged(updated), cx);
        },
    ));
    glass_ctrl = glass_ctrl.child(value_badge(
        "appearance-opacity-value",
        format!("{current}%"),
        theme,
    ));
    glass_ctrl = glass_ctrl.child(stepper_btn(
        cx,
        "appearance-opacity-inc",
        "Increase glass opacity by 5 percent",
        "+",
        theme,
        |this, cx| {
            let mut updated = this.state.app_settings.clone();
            let next = updated.appearance.glass_opacity_pct.saturating_add(5);
            updated.appearance.glass_opacity_pct = AppearanceSettings::clamped_opacity_value(next);
            this.dispatch(Message::AppSettingsChanged(updated), cx);
        },
    ));
    for pct in [5_u8, 25, 50, 78, 100] {
        glass_ctrl = glass_ctrl.child(settings_chip(
            cx,
            &format!("appearance-opacity-{pct}"),
            &format!("{pct}%"),
            current == pct,
            theme,
            move |this, cx| {
                let mut updated = this.state.app_settings.clone();
                updated.appearance.glass_opacity_pct =
                    AppearanceSettings::clamped_opacity_value(pct);
                this.dispatch(Message::AppSettingsChanged(updated), cx);
            },
        ));
    }

    let row_glass = settings_row(
        "settings-row-glass-strength",
        "appearance-opacity-label",
        "Glass strength",
        "Higher % = denser frosted glass; lower % = more transparent (5%–100%).",
        glass_ctrl.into_any_element(),
        theme,
    );

    let current_main = this.state.app_settings.appearance.main_bg_opacity_pct;
    let mut main_ctrl = h_flex().items_center().gap(px(theme.space_2));
    main_ctrl = main_ctrl.child(stepper_btn(
        cx,
        "appearance-main-bg-opacity-dec",
        "Decrease main background opacity by 5 percent",
        "−",
        theme,
        |this, cx| {
            let mut updated = this.state.app_settings.clone();
            let next = updated.appearance.main_bg_opacity_pct.saturating_sub(5);
            updated.appearance.main_bg_opacity_pct =
                AppearanceSettings::clamped_main_bg_opacity_value(next);
            this.dispatch(Message::AppSettingsChanged(updated), cx);
        },
    ));
    main_ctrl = main_ctrl.child(value_badge(
        "appearance-main-bg-opacity-value",
        format!("{current_main}%"),
        theme,
    ));
    main_ctrl = main_ctrl.child(stepper_btn(
        cx,
        "appearance-main-bg-opacity-inc",
        "Increase main background opacity by 5 percent",
        "+",
        theme,
        |this, cx| {
            let mut updated = this.state.app_settings.clone();
            let next = updated.appearance.main_bg_opacity_pct.saturating_add(5);
            updated.appearance.main_bg_opacity_pct =
                AppearanceSettings::clamped_main_bg_opacity_value(next);
            this.dispatch(Message::AppSettingsChanged(updated), cx);
        },
    ));
    for pct in [0_u8, 20, 40, 70, 100] {
        main_ctrl = main_ctrl.child(settings_chip(
            cx,
            &format!("appearance-main-bg-opacity-{pct}"),
            &format!("{pct}%"),
            current_main == pct,
            theme,
            move |this, cx| {
                let mut updated = this.state.app_settings.clone();
                updated.appearance.main_bg_opacity_pct =
                    AppearanceSettings::clamped_main_bg_opacity_value(pct);
                this.dispatch(Message::AppSettingsChanged(updated), cx);
            },
        ));
    }

    let row_main = settings_row(
        "settings-row-main-bg-opacity",
        "appearance-main-bg-opacity-label",
        "Main canvas opacity",
        "Opacity behind pages and chat: 0% = clear through to blurred desktop, 100% = solid.",
        main_ctrl.into_any_element(),
        theme,
    );

    let inner = section_card("Glass & background", theme)
        .child(settings_rows_list(vec![row_glass, row_main], theme));
    div()
        .debug_selector(|| "appearance-group-glass".to_string())
        .w_full()
        .child(v_flex().w_full().child(inner))
        .into_any_element()
}
