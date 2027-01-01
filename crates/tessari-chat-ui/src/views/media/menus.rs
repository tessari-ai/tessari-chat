//! Shared accessible button/choice and labeled field builders for Media Studio views (`R-009`).

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled, Window,
};

use crate::theme::Theme;
use crate::views::RootView;

pub(crate) fn action_button<F>(
    sel: &'static str,
    label: &str,
    selected: bool,
    is_switch: bool,
    theme: &Theme,
    on_click: F,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div>
where
    F: Fn(&mut RootView, &mut Window, &mut Context<RootView>) + 'static,
{
    let t = theme.colors;
    div()
        .id(sel)
        .debug_selector(move || sel.to_string())
        .role(if is_switch {
            Role::Switch
        } else {
            Role::Button
        })
        .aria_label(label.to_string())
        .aria_selected(selected)
        .cursor_pointer()
        .min_h(px(32.0))
        .min_w(px(32.0))
        .px(px(12.0))
        .py(px(6.0))
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(if selected { t.accent } else { t.border })
        .bg(if selected {
            t.surface_hover
        } else {
            t.surface_base
        })
        .text_color(if selected { t.accent } else { t.text_primary })
        .font_weight(if selected {
            FontWeight::BOLD
        } else {
            FontWeight::NORMAL
        })
        .text_sm()
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.0))
        .active(|s| s.opacity(0.85))
        .child(label.to_string())
        .on_click(cx.listener(move |this, _e, w, cx| on_click(this, w, cx)))
}

pub(crate) fn section_label(label: &str, theme: &Theme) -> gpui::Div {
    div()
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme.colors.text_secondary)
        .child(label.to_string())
}

pub(crate) fn field_block(label: &str, inner: impl IntoElement, theme: &Theme) -> gpui::Div {
    gpui_component::v_flex()
        .w_full()
        .gap(px(4.0))
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.colors.text_primary)
                .child(label.to_string()),
        )
        .child(inner)
}

pub(crate) fn input_box(
    sel: &'static str,
    inner: impl IntoElement,
    theme: &Theme,
) -> gpui::AnyElement {
    div()
        .id(sel)
        .debug_selector(move || sel.to_string())
        .w_full()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(theme.colors.border)
        .bg(theme.colors.surface_base)
        .p(px(6.0))
        .child(inner)
        .into_any_element()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GateFlags {
    pub enabled: bool,
    pub selected: bool,
    pub is_switch: bool,
}

pub(crate) fn gated_button<F>(
    sel: String,
    label: &str,
    flags: GateFlags,
    theme: &Theme,
    on_click: F,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div>
where
    F: Fn(&mut RootView, &mut Window, &mut Context<RootView>) + 'static,
{
    let t = theme.colors;
    let aria = if flags.enabled {
        label.to_string()
    } else {
        format!("{label} (disabled)")
    };
    let mut btn = div()
        .id(gpui::SharedString::from(sel.clone()))
        .debug_selector(move || sel.clone())
        .role(if flags.is_switch {
            gpui::Role::Switch
        } else {
            gpui::Role::Button
        })
        .aria_label(aria)
        .aria_selected(flags.selected)
        .min_h(px(32.0))
        .min_w(px(32.0))
        .px(px(10.0))
        .py(px(6.0))
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(if flags.selected { t.accent } else { t.border })
        .bg(if flags.selected {
            t.surface_hover
        } else {
            t.surface_base
        })
        .text_color(if flags.selected {
            t.accent
        } else {
            t.text_primary
        })
        .font_weight(if flags.selected {
            FontWeight::BOLD
        } else {
            FontWeight::NORMAL
        })
        .text_sm()
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.0))
        .child(label.to_string());
    if flags.enabled {
        btn = btn
            .cursor_pointer()
            .active(|s| s.opacity(0.85))
            .on_click(cx.listener(move |this, _e, w, cx| on_click(this, w, cx)));
    } else {
        btn = btn.opacity(0.5);
    }
    btn
}
