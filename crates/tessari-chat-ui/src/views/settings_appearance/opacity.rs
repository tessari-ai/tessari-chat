//! Appearance Glass opacity («Непрозрачность стекла, %») controls card.

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::Message;
use crate::app_settings::AppearanceSettings;
use crate::theme::Theme;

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
                        .child("Непрозрачность стекла, % (Glass opacity)"),
                )
                .child(
                    div()
                        .id("appearance-opacity-value")
                        .debug_selector(|| "appearance-opacity-value".to_string())
                        .text_sm()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.accent)
                        .child(format!("{current}%")),
                ),
        )
        .child(caption(
            "Higher % = denser glass; lower % = more transparent. Clamped to safe bounds 25%–100% for readable text.",
            theme,
        ))
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .children([25_u8, 50, 78, 100].into_iter().map(|pct| {
                    option_chip(
                        cx,
                        &format!("appearance-opacity-{pct}"),
                        &format!("{pct}%"),
                        current == pct,
                        theme,
                        move |this, cx| {
                            let mut updated = this.state.app_settings.clone();
                            updated.appearance.glass_opacity_pct = AppearanceSettings::clamped_opacity_value(pct);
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
                        .id("appearance-opacity-dec")
                        .debug_selector(|| "appearance-opacity-dec".to_string())
                        .role(Role::Button)
                        .aria_label("Decrease glass opacity by 5 percent")
                        .cursor_pointer()
                        .px_3()
                        .py_1()
                        .rounded(px(theme.radius_interactive))
                        .bg(t.surface_raised)
                        .text_color(t.text_primary)
                        .text_xs()
                        .child("− 5%")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            let mut updated = this.state.app_settings.clone();
                            let next = updated.appearance.glass_opacity_pct.saturating_sub(5);
                            updated.appearance.glass_opacity_pct = AppearanceSettings::clamped_opacity_value(next);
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
                        .px_3()
                        .py_1()
                        .rounded(px(theme.radius_interactive))
                        .bg(t.surface_raised)
                        .text_color(t.text_primary)
                        .text_xs()
                        .child("+ 5%")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            let mut updated = this.state.app_settings.clone();
                            let next = updated.appearance.glass_opacity_pct.saturating_add(5);
                            updated.appearance.glass_opacity_pct = AppearanceSettings::clamped_opacity_value(next);
                            this.dispatch(Message::AppSettingsChanged(updated), cx);
                        })),
                )
                .child(v_flex().flex_1()),
        )
        .into_any_element()
}
