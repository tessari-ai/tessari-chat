//! Expanded Glass sidebar controls: search pill, primary New chat CTA and Night mode switch row.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled,
};

use crate::app::Message;
use crate::theme::Theme;
use crate::views::glass::glass_pill_switch;
use crate::views::RootView;

/// Brand logo badge using official indigo tile (`#6562E4` from docs/brand/logo.svg) and pale mark (no yellow-lime fill).
pub(super) fn brand_logo_badge(theme: &Theme, selector: &'static str) -> gpui::Stateful<gpui::Div> {
    let tile_bg: gpui::Hsla = gpui::Rgba {
        r: 101.0 / 255.0,
        g: 98.0 / 255.0,
        b: 228.0 / 255.0,
        a: 1.0,
    }
    .into();
    let mark_color: gpui::Hsla = gpui::Rgba {
        r: 244.0 / 255.0,
        g: 244.0 / 255.0,
        b: 1.0,
        a: 1.0,
    }
    .into();
    div()
        .id(selector)
        .debug_selector(move || selector.to_string())
        .size(px(36.0))
        .flex_none()
        .rounded(px(10.0))
        .bg(tile_bg)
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
                .text_color(mark_color),
        )
}

/// Inline sidebar search input: click focuses input only; Enter opens message search overlay with typed query.
pub(super) fn search_pill(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    use gpui::Focusable as _;

    let t = theme.colors;
    div()
        .id("sidebar-search-pill")
        .debug_selector(|| "sidebar-search-pill".to_string())
        .aria_label("Search messages input (Enter to open)")
        .w_full()
        .h(px(36.0))
        .mt(px(12.0))
        .rounded(px(10.0))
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
        .px(px(10.0))
        .flex()
        .items_center()
        .gap(px(8.0))
        .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, window, cx| {
            if event.keystroke.key.as_str() == "enter" {
                cx.stop_propagation();
                let q = this.sidebar_search_input.read(cx).value().to_string();
                this.open_chat_msg_search(cx);
                this.chat_msg_search_input.update(cx, |inp, icx| {
                    inp.set_value(q, window, icx);
                });
                this.run_chat_msg_search(cx);
                let fh = this.chat_msg_search_input.focus_handle(cx);
                fh.focus(window, cx);
            }
        }))
        .child(crate::views::glass::ui_icon(
            "search",
            15.0,
            t.text_secondary,
        ))
        .child(
            div().flex_1().min_w_0().child(
                gpui_component::input::Input::new(&this.sidebar_search_input)
                    .appearance(false)
                    .text_color(t.text_primary)
                    .h(px(32.0))
                    .w_full()
                    .px_0(),
            ),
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
