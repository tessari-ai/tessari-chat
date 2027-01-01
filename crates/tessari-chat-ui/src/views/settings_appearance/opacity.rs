//! Appearance Glass opacity («Непрозрачность стекла, %») controls card.

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::Message;
use crate::app_settings::AppearanceSettings;
use crate::theme::Theme;
use crate::views::glass::{ui_button_style, ButtonSize, ButtonVariant};

use super::super::settings::{caption, section_card};
use super::super::RootView;
use super::cards::option_chip;

pub(super) fn glass_opacity_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let current = this.state.app_settings.appearance.glass_opacity_pct;
    let t = theme.colors;
    let step_st = ui_button_style(ButtonVariant::Secondary, ButtonSize::Sm, false, theme);
    section_card("Glass opacity", theme)
        .child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .id("appearance-opacity-label")
                        .debug_selector(|| "appearance-opacity-label".to_string())
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child("Glass strength"),
                )
                .child(
                    div()
                        .id("appearance-opacity-value")
                        .debug_selector(|| "appearance-opacity-value".to_string())
                        .px(px(10.0))
                        .py(px(2.0))
                        .rounded(px(8.0))
                        .bg(t.accent)
                        .text_sm()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.text_on_accent)
                        .child(format!("{current}%")),
                ),
        )
        .child(caption(
            "Higher % = denser glass; lower % = more transparent. Adjustable bounds 5%–100%.",
            theme,
        ))
        .child(h_flex().gap(px(theme.space_2)).items_center().children(
            [5_u8, 25, 50, 78, 100].into_iter().map(|pct| {
                option_chip(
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
                )
            }),
        ))
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .child(
                    div()
                        .id("appearance-opacity-dec")
                        .debug_selector(|| "appearance-opacity-dec".to_string())
                        .role(Role::Button)
                        .aria_label("Decrease glass opacity by 5 percent")
                        .cursor_pointer()
                        .h(px(step_st.height))
                        .px(px(step_st.pad_x))
                        .rounded(px(step_st.radius))
                        .border_1()
                        .border_color(step_st.rim)
                        .bg(step_st.bg)
                        .text_color(step_st.text)
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xs()
                        .child("− 5%")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            let mut updated = this.state.app_settings.clone();
                            let next = updated.appearance.glass_opacity_pct.saturating_sub(5);
                            updated.appearance.glass_opacity_pct =
                                AppearanceSettings::clamped_opacity_value(next);
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        })),
                )
                .child(
                    div()
                        .id("appearance-opacity-inc")
                        .debug_selector(|| "appearance-opacity-inc".to_string())
                        .role(Role::Button)
                        .aria_label("Increase glass opacity by 5 percent")
                        .cursor_pointer()
                        .h(px(step_st.height))
                        .px(px(step_st.pad_x))
                        .rounded(px(step_st.radius))
                        .border_1()
                        .border_color(step_st.rim)
                        .bg(step_st.bg)
                        .text_color(step_st.text)
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xs()
                        .child("+ 5%")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            let mut updated = this.state.app_settings.clone();
                            let next = updated.appearance.glass_opacity_pct.saturating_add(5);
                            updated.appearance.glass_opacity_pct =
                                AppearanceSettings::clamped_opacity_value(next);
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        })),
                )
                .child(v_flex().flex_1()),
        )
        .into_any_element()
}

pub(super) fn main_background_opacity_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let current = this.state.app_settings.appearance.main_bg_opacity_pct;
    let t = theme.colors;
    let step_st = ui_button_style(ButtonVariant::Secondary, ButtonSize::Sm, false, theme);
    section_card("Main background opacity", theme)
        .child(
            h_flex()
                .w_full()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .id("appearance-main-bg-opacity-label")
                        .debug_selector(|| "appearance-main-bg-opacity-label".to_string())
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child("Main canvas opacity"),
                )
                .child(
                    div()
                        .id("appearance-main-bg-opacity-value")
                        .debug_selector(|| "appearance-main-bg-opacity-value".to_string())
                        .px(px(10.0))
                        .py(px(2.0))
                        .rounded(px(8.0))
                        .bg(t.accent)
                        .text_sm()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.text_on_accent)
                        .child(format!("{current}%")),
                ),
        )
        .child(caption(
            "Opacity of the main background surface behind pages and chat: 0% = clear through to blurred desktop, 100% = solid.",
            theme,
        ))
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .children([0_u8, 20, 40, 70, 100].into_iter().map(|pct| {
                    option_chip(
                        cx,
                        &format!("appearance-main-bg-opacity-{pct}"),
                        &format!("{pct}%"),
                        current == pct,
                        theme,
                        move |this, cx| {
                            let mut updated = this.state.app_settings.clone();
                            updated.appearance.main_bg_opacity_pct =
                                AppearanceSettings::clamped_main_bg_opacity_value(pct);
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        },
                    )
                })),
        )
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .child(
                    div()
                        .id("appearance-main-bg-opacity-dec")
                        .debug_selector(|| "appearance-main-bg-opacity-dec".to_string())
                        .role(Role::Button)
                        .aria_label("Decrease main background opacity by 5 percent")
                        .cursor_pointer()
                        .h(px(step_st.height))
                        .px(px(step_st.pad_x))
                        .rounded(px(step_st.radius))
                        .border_1()
                        .border_color(step_st.rim)
                        .bg(step_st.bg)
                        .text_color(step_st.text)
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xs()
                        .child("− 5%")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            let mut updated = this.state.app_settings.clone();
                            let next = updated.appearance.main_bg_opacity_pct.saturating_sub(5);
                            updated.appearance.main_bg_opacity_pct =
                                AppearanceSettings::clamped_main_bg_opacity_value(next);
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        })),
                )
                .child(
                    div()
                        .id("appearance-main-bg-opacity-inc")
                        .debug_selector(|| "appearance-main-bg-opacity-inc".to_string())
                        .role(Role::Button)
                        .aria_label("Increase main background opacity by 5 percent")
                        .cursor_pointer()
                        .h(px(step_st.height))
                        .px(px(step_st.pad_x))
                        .rounded(px(step_st.radius))
                        .border_1()
                        .border_color(step_st.rim)
                        .bg(step_st.bg)
                        .text_color(step_st.text)
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xs()
                        .child("+ 5%")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            let mut updated = this.state.app_settings.clone();
                            let next = updated.appearance.main_bg_opacity_pct.saturating_add(5);
                            updated.appearance.main_bg_opacity_pct =
                                AppearanceSettings::clamped_main_bg_opacity_value(next);
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        })),
                )
                .child(v_flex().flex_1()),
        )
        .into_any_element()
}
