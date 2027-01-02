//! Shared icon buttons, top-right toggle and browser toolbar rows for preview panel.

use gpui::{
    div, transparent_black, AppContext, FontWeight, InteractiveElement, IntoElement, ParentElement,
    Role, StatefulInteractiveElement, Styled,
};
use gpui::{px, AnyElement, Context, Hsla};
use gpui_component::h_flex;
use gpui_component::input::Input;

use super::super::RootView;
use crate::theme::Theme;
use crate::views::glass::{
    field_style, ui_button_style, ui_icon, ButtonSize, ButtonVariant, MODAL_CLOSE_GLYPH,
};

pub(crate) const PANEL_TOGGLE_ICON_PX: f32 = 16.0;

#[derive(Clone, Copy)]
pub(crate) struct IconButtonSpec {
    pub(crate) id: &'static str,
    pub(crate) selector: &'static str,
    pub(crate) aria: &'static str,
    pub(crate) tip: &'static str,
    pub(crate) icon_stem: &'static str,
}

pub(crate) fn icon_button(
    spec: IconButtonSpec,
    theme: &Theme,
    active: bool,
    icon_color: Hsla,
    cx: &mut Context<RootView>,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> AnyElement {
    let t = theme.colors;
    let bg = if active {
        if theme.is_glass() {
            t.glass_active_pill
        } else {
            t.surface_hover
        }
    } else {
        transparent_black()
    };
    div()
        .id(spec.id)
        .debug_selector(move || spec.selector.to_string())
        .role(Role::Button)
        .aria_label(spec.aria)
        .cursor_pointer()
        .w(px(26.0))
        .h(px(26.0))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(theme.radius_interactive))
        .bg(bg)
        .active(|s| s.opacity(0.78))
        .tooltip(move |_, cx| {
            cx.new(|_| gpui_component::tooltip::Tooltip::new(spec.tip))
                .into()
        })
        .child(ui_icon(spec.icon_stem, PANEL_TOGGLE_ICON_PX, icon_color))
        .on_click(cx.listener(move |this, _event, _window, cx| {
            action(this, cx);
        }))
        .into_any_element()
}

pub(crate) fn preview_toggle_button(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let is_open = this.preview_should_mount();
    let tip = if is_open {
        "Hide preview"
    } else {
        "Show preview — browse sites, localhost apps and HTML games beside chat"
    };
    icon_button(
        IconButtonSpec {
            id: "preview-panel-toggle-btn",
            selector: "preview-panel-toggle-btn",
            aria: "Toggle preview panel",
            tip,
            icon_stem: "sidebar-right",
        },
        theme,
        is_open,
        if is_open { t.accent } else { t.text_secondary },
        cx,
        |this, cx| this.toggle_preview(cx),
    )
}

pub(super) fn header_row(theme: &Theme, cx: &mut Context<RootView>) -> gpui::Div {
    let t = theme.colors;
    let rim = if theme.is_glass() {
        t.hairline_rim
    } else {
        t.border
    };
    let close_btn = div()
        .id("preview-panel-close-btn")
        .debug_selector(|| "preview-panel-close-btn".to_string())
        .role(Role::Button)
        .aria_label("Close preview")
        .cursor_pointer()
        .w(px(28.0))
        .h(px(28.0))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(theme.radius_interactive))
        .bg(if theme.is_glass() {
            t.glass_hover_pill
        } else {
            t.surface_hover
        })
        .border_1()
        .border_color(rim)
        .text_size(px(13.0))
        .font_weight(FontWeight::MEDIUM)
        .text_color(t.text_secondary)
        .active(|s| s.opacity(0.82))
        .tooltip(move |_, cx| {
            cx.new(|_| gpui_component::tooltip::Tooltip::new("Close preview"))
                .into()
        })
        .child(MODAL_CLOSE_GLYPH)
        .on_click(cx.listener(|this, _event, window, cx| {
            this.close_preview(window, cx);
        }));

    h_flex()
        .w_full()
        .h(px(40.0))
        .flex_none()
        .px_3()
        .gap_2()
        .items_center()
        .border_b_1()
        .border_color(rim)
        .child(ui_icon("globe", 15.0, t.text_secondary))
        .child(
            div()
                .text_size(px(13.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child("Preview"),
        )
        .child(div().flex_1().min_w_0())
        .child(close_btn)
}

pub(super) fn toolbar_row(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> gpui::Div {
    let t = theme.colors;
    let rim = if theme.is_glass() {
        t.hairline_rim
    } else {
        t.border
    };
    let fs = field_style(theme, false);
    let go_st = ui_button_style(ButtonVariant::Secondary, ButtonSize::Sm, false, theme);
    let go_btn = div()
        .id("preview-go-btn")
        .debug_selector(|| "preview-go-btn".to_string())
        .role(Role::Button)
        .aria_label("Open URL in preview")
        .cursor_pointer()
        .h(px(28.0))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .px_2()
        .rounded(px(theme.radius_interactive))
        .bg(go_st.bg)
        .border_1()
        .border_color(go_st.rim)
        .active(|s| s.opacity(0.82))
        .tooltip(move |_, cx| {
            cx.new(|_| gpui_component::tooltip::Tooltip::new("Go to address"))
                .into()
        })
        .child(div().text_size(px(13.0)).text_color(go_st.text).child("Go"))
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.submit_preview_address_from_input(cx);
        }));

    let external_btn = icon_button(
        IconButtonSpec {
            id: "preview-open-external-btn",
            selector: "preview-open-external-btn",
            aria: "Open current URL in system browser",
            tip: "Open in system browser",
            icon_stem: "external-link",
        },
        theme,
        false,
        t.text_secondary,
        cx,
        |this, cx| {
            let from_url = this.preview_url.clone();
            let from_input = this.preview_address.read(cx).value().trim().to_string();
            let target =
                from_url.or_else(|| super::policy::normalize_preview_url(&from_input).ok());
            if let Some(url) = target {
                cx.open_url(&url);
            }
        },
    );

    h_flex()
        .w_full()
        .h(px(46.0))
        .flex_none()
        .px_2()
        .gap_1()
        .items_center()
        .border_b_1()
        .border_color(rim)
        .child(icon_button(
            IconButtonSpec {
                id: "preview-back-btn",
                selector: "preview-back-btn",
                aria: "Go back in preview history",
                tip: "Back",
                icon_stem: "chevron-left",
            },
            theme,
            false,
            t.text_primary,
            cx,
            |this, cx| this.preview_back(cx),
        ))
        .child(icon_button(
            IconButtonSpec {
                id: "preview-forward-btn",
                selector: "preview-forward-btn",
                aria: "Go forward in preview history",
                tip: "Forward",
                icon_stem: "chevron-right",
            },
            theme,
            false,
            t.text_primary,
            cx,
            |this, cx| this.preview_forward(cx),
        ))
        .child(icon_button(
            IconButtonSpec {
                id: "preview-reload-btn",
                selector: "preview-reload-btn",
                aria: "Reload current preview page",
                tip: "Reload",
                icon_stem: "reload",
            },
            theme,
            false,
            t.text_primary,
            cx,
            |this, cx| this.preview_reload(cx),
        ))
        .child(
            div()
                .id("preview-address-input")
                .debug_selector(|| "preview-address-input".to_string())
                .flex_1()
                .min_w_0()
                .h(px(32.0))
                .flex()
                .items_center()
                .px_2()
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(fs.rim)
                .bg(fs.bg)
                .child(
                    Input::new(&this.preview_address)
                        .appearance(false)
                        .w_full()
                        .text_color(t.text_primary),
                ),
        )
        .child(go_btn)
        .child(external_btn)
}
