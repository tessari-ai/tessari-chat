//! Rendering for the right preview panel (`push` side column body + states).

use gpui::{
    div, px, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    Styled, Window,
};
use gpui_component::v_flex;

use super::super::RootView;
use super::policy::effective_preview_width;
use super::toolbar::{header_row, toolbar_row};
use super::NativePreviewWebView;
use crate::theme::Theme;

pub(crate) fn preview_panel_element(
    this: &RootView,
    theme: &Theme,
    window: &Window,
    cx: &mut Context<RootView>,
) -> Option<AnyElement> {
    if !this.preview_should_mount() {
        return None;
    }
    let t = theme.colors;
    let vw = f32::from(window.viewport_size().width);
    let panel_w = effective_preview_width(vw, this.preview_preferred_width);
    let rim = if theme.is_glass() {
        t.hairline_rim
    } else {
        t.border
    };
    let panel_bg = if theme.is_glass() {
        t.glass_panel
    } else {
        t.surface_base
    };
    let native_available = NativePreviewWebView::is_available();
    let native_visible = !this.preview_overlay_open();
    let view_entity = cx.entity();

    let error_strip = this.preview_error.clone().map(|msg| {
        v_flex()
            .w_full()
            .flex_none()
            .px_3()
            .py_2()
            .gap_1()
            .border_b_1()
            .border_color(t.error)
            .bg(t.surface_overlay)
            .child(div().text_size(px(13.0)).text_color(t.error).child(msg))
            .child(
                div()
                    .text_size(px(12.5))
                    .text_color(t.text_secondary)
                    .child(
                        "Allowed: http:// and https:// addresses (loopback localhost included). \
                     file:, javascript:, data: and embedded passwords are blocked.",
                    ),
            )
    });

    let browser_body: AnyElement = if this.preview_url.is_some() && native_available {
        gpui::canvas(
            move |bounds, window, app_cx: &mut gpui::App| {
                view_entity.update(app_cx, |this, _cx| {
                    let cmd = this.preview_next_action.take();
                    this.preview_native
                        .sync(window, bounds, native_visible, cmd);
                });
            },
            |_bounds, _unit: (), _window, _cx| {},
        )
        .size_full()
        .into_any_element()
    } else if this.preview_url.is_some() {
        v_flex()
            .size_full()
            .p_4()
            .gap_2()
            .child(
                div()
                    .text_size(px(14.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(t.text_primary)
                    .child("Open this address in your system browser"),
            )
            .child(
                div()
                    .text_size(px(13.0))
                    .text_color(t.text_secondary)
                    .child("Embedded web preview is available on macOS."),
            )
            .into_any_element()
    } else {
        v_flex()
            .size_full()
            .p_4()
            .gap_2()
            .child(
                div()
                    .text_size(px(14.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(t.text_primary)
                    .child("Preview sites, apps and games"),
            )
            .child(
                div()
                    .text_size(px(13.0))
                    .text_color(t.text_secondary)
                    .child(
                        "Type an http:// or https:// URL above — localhost dev servers \
                     (like http://localhost:3000) work directly.",
                    ),
            )
            .child(
                div()
                    .text_size(px(13.0))
                    .text_color(t.text_secondary)
                    .child(
                        "When the model builds a site and calls present on an .html file, \
                     this panel opens automatically.",
                    ),
            )
            .into_any_element()
    };

    let panel_base = v_flex()
        .id("preview-panel")
        .debug_selector(|| "preview-panel".to_string())
        .w(px(panel_w))
        .h_full()
        .flex_none()
        .min_h_0()
        .overflow_hidden()
        .border_l_1()
        .border_color(rim)
        .bg(panel_bg)
        .child(header_row(theme, cx))
        .child(crate::views::workspace_panel::panel::workspace_tabs_bar(
            this, theme, cx,
        ));
    let body =
        crate::views::workspace_panel::panel::select_workspace_body(this, theme, browser_body, cx);
    Some(match this.workspace_panel.tab {
        crate::views::workspace_panel::model::WorkspaceTab::Browser => panel_base
            .child(toolbar_row(this, theme, cx))
            .children(error_strip)
            .child(body)
            .into_any_element(),
        _ => panel_base.child(body).into_any_element(),
    })
}
