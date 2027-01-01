//! Expanded Glass sidebar controls: search pill, primary New chat CTA and Night mode switch row.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled,
};

use crate::app::Message;
use crate::theme::Theme;
use crate::views::glass::glass_pill_switch;
use crate::views::RootView;

/// Shared `36x36` lime badge carrying our Tessari `T` + mesh brand mark SVG (explicit `text_color` required by GPUI `Svg`).
pub(super) fn brand_logo_badge(theme: &Theme, selector: &'static str) -> gpui::Stateful<gpui::Div> {
    div()
        .id(selector)
        .debug_selector(move || selector.to_string())
        .size(px(36.0))
        .flex_none()
        .rounded(px(999.0))
        .bg(theme.colors.brand_lime)
        .border_1()
        .border_color(theme.colors.hairline_rim)
        .flex()
        .items_center()
        .justify_center()
        .child(
            gpui::svg()
                .data(include_bytes!("../../../assets/logo-mark-clean.svg"))
                .w(px(26.0))
                .h(px(26.0))
                .flex_none()
                .text_color(theme.colors.text_on_lime),
        )
}

/// Full-pill search affordance (`36px`) with shortcut chip `⌘K` opening chat message search.
pub(super) fn search_pill(
    _this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    div()
        .id("sidebar-search-pill")
        .debug_selector(|| "sidebar-search-pill".to_string())
        .role(Role::Button)
        .aria_label("Search chats and messages")
        .cursor_pointer()
        .w_full()
        .h(px(36.0))
        .mt(px(12.0))
        .rounded(px(999.0))
        .bg(if theme.is_glass() {
            t.glass_hover_pill
        } else {
            t.surface_hover
        })
        .border_1()
        .border_color(if theme.is_glass() {
            t.hairline_rim
        } else {
            t.border
        })
        .px(px(12.0))
        .flex()
        .items_center()
        .justify_between()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(crate::views::glass::ui_icon(
                    "search",
                    15.0,
                    t.text_secondary,
                )),
        )
        .child(
            div()
                .id(SharedString::from("sidebar-search-kbd-el"))
                .debug_selector(|| "sidebar-search-kbd".to_string())
                .px(px(6.0))
                .py(px(1.0))
                .rounded(px(theme.glass.kbd_chip_radius))
                .bg(if theme.is_glass() {
                    t.glass_hover_pill
                } else {
                    gpui::transparent_black()
                })
                .text_xs()
                .text_color(t.text_secondary)
                .child("\u{2318}K"),
        )
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.open_chat_msg_search(cx);
        }))
}

/// Accent full-pill `New chat` CTA (`new-chat` selector preserved, sits above chat list per `R-004`).
pub(super) fn new_chat_cta(
    _this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    div()
        .id("new-chat")
        .debug_selector(|| "new-chat".to_string())
        .role(Role::Button)
        .aria_label("New chat")
        .cursor_pointer()
        .w_full()
        .h(px(36.0))
        .mt(px(10.0))
        .rounded(px(999.0))
        .bg(t.accent)
        .text_color(t.text_on_accent)
        .font_weight(FontWeight::BOLD)
        .text_sm()
        .flex()
        .items_center()
        .justify_center()
        .gap(px(8.0))
        .child("+")
        .child("New chat")
        .active(|s| s.opacity(0.9))
        .on_click(cx.listener(|this, event, window, cx| this.new_chat(event, window, cx)))
}

/// `Night mode` switch row rendered BELOW `bottom-nav-bar` (keeps bottom nav 5-row compact geometry).
pub(super) fn night_mode_row(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Div {
    let t = theme.colors;
    let night_on = this.state.app_settings.appearance.night_mode_on();
    div()
        .w_full()
        .h(px(32.0))
        .mt(px(4.0))
        .px(px(crate::menu_density::row_px_px(theme)))
        .flex()
        .items_center()
        .justify_between()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(crate::menu_density::icon_label_gap_px(theme)))
                .child(
                    div()
                        .id("night-mode-icon-slot")
                        .debug_selector(|| "night-mode-icon".to_string())
                        .w(px(crate::menu_density::icon_slot_px(theme)))
                        .h(px(crate::menu_density::slot_inner_box_height_px(theme)))
                        .flex_none()
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(crate::views::glass::ui_icon("moon", 14.0, t.text_secondary)),
                )
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .child("Night mode"),
                ),
        )
        .child(glass_pill_switch(
            "night-mode-switch",
            "Night mode",
            night_on,
            theme,
            cx,
            move |this, cx| {
                let mut updated = this.state.app_settings.clone();
                let next = !updated.appearance.night_mode_on();
                updated.appearance.set_night_mode(next);
                this.dispatch(Message::AppSettingsChanged(updated), cx);
            },
        ))
}

/// Adjacent light frosted tooltip pill (`Role::Tooltip`, `glass_tooltip` fill, dark `text_on_tooltip` text).
pub(super) fn rail_tooltip_pill(text: &str, theme: &Theme) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    div()
        .id("rail-tooltip-el")
        .debug_selector(|| "rail-tooltip".to_string())
        .role(Role::Tooltip)
        .aria_label(text.to_string())
        .rounded(px(999.0))
        .bg(t.glass_tooltip)
        .border_1()
        .border_color(t.hairline_rim)
        .text_color(t.text_on_tooltip)
        .text_sm()
        .font_weight(FontWeight::MEDIUM)
        .whitespace_nowrap()
        .px(px(12.0))
        .py(px(5.0))
        .flex()
        .items_center()
        .child(text.to_string())
}
