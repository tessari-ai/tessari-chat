//! Liquid Glass controls: iOS capsule switches, circular glass buttons and icon squircle tiles.

use gpui::{
    div, px, Context, Div, FontWeight, Hsla, InteractiveElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled,
};

use crate::theme::Theme;
use crate::views::RootView;

/// iOS-style capsule pill switch (`ON`: accent track, dark thumb right; `OFF`: dark/grey track, light thumb left).
/// Thumb position is an explicit non-color state channel.
pub fn glass_pill_switch(
    selector: &str,
    label: &str,
    on: bool,
    theme: &Theme,
    cx: &mut Context<RootView>,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> gpui::Stateful<Div> {
    let sel = selector.to_string();
    let aria = format!("{label}: {}", if on { "ON" } else { "OFF" });
    let track_bg = if on {
        theme.glass.switch_on_track
    } else {
        theme.glass.switch_off_track
    };
    let thumb_bg = if on {
        theme.glass.switch_on_thumb
    } else {
        theme.glass.switch_off_thumb
    };
    let track = div()
        .id(SharedString::from(selector.to_string()))
        .debug_selector(move || sel.clone())
        .role(Role::Button)
        .aria_label(aria)
        .cursor_pointer()
        .w(px(42.0))
        .h(px(24.0))
        .rounded(px(999.0))
        .border_1()
        .border_color(if on {
            theme.glass.switch_on_track
        } else {
            theme.colors.hairline_rim
        })
        .bg(track_bg)
        .flex()
        .items_center()
        .px(px(2.0));
    let track = if on {
        track.justify_end()
    } else {
        track.justify_start()
    };
    track
        .child(
            div()
                .size(px(18.0))
                .rounded(px(999.0))
                .bg(thumb_bg)
                .flex_none(),
        )
        .active(|s| s.opacity(0.88))
        .on_click(cx.listener(move |this, _event, _window, cx| {
            action(this, cx);
        }))
}

/// Circular frosted button (`28px` default circular hit visual, light or dark glass fill).
pub fn glass_circle_button(
    selector: &str,
    glyph: &'static str,
    aria: &str,
    light_style: bool,
    theme: &Theme,
    cx: &mut Context<RootView>,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> gpui::Stateful<Div> {
    let sel = selector.to_string();
    let bg = if light_style {
        theme.glass.tooltip
    } else {
        theme.glass.hover_pill
    };
    let fg = if light_style {
        theme.glass.tooltip_text
    } else {
        theme.colors.text_primary
    };
    div()
        .id(SharedString::from(selector.to_string()))
        .debug_selector(move || sel.clone())
        .role(Role::Button)
        .aria_label(aria.to_string())
        .cursor_pointer()
        .size(px(28.0))
        .flex_none()
        .rounded(px(999.0))
        .border_1()
        .border_color(theme.colors.hairline_rim)
        .bg(bg)
        .text_color(fg)
        .text_xs()
        .font_weight(gpui::FontWeight::BOLD)
        .flex()
        .items_center()
        .justify_center()
        .child(glyph)
        .active(|s| s.opacity(0.88))
        .on_click(cx.listener(move |this, _event, _window, cx| {
            action(this, cx);
        }))
}

/// Squircle icon badge tile with a single monochrome glyph (`R-003` compliant — flat tinted glass).
pub fn glass_squircle_icon_tile(glyph: &'static str, theme: &Theme, accent_tinted: bool) -> Div {
    div()
        .size(px(28.0))
        .flex_none()
        .rounded(px(8.0))
        .bg(if accent_tinted {
            theme.glass.active_pill
        } else {
            theme.glass.hover_pill
        })
        .text_color(if accent_tinted {
            theme.colors.accent
        } else {
            theme.colors.text_primary
        })
        .text_xs()
        .font_weight(gpui::FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .child(glyph)
}

/// Typed inputs for an accent swatch (`glass_swatch` options struct).
#[derive(Debug, Clone, Copy)]
pub struct SwatchSpec<'a> {
    pub button_selector: &'a str,
    pub ring_outer_selector: &'a str,
    pub ring_inner_selector: &'a str,
    pub color: Hsla,
    pub label: &'a str,
    pub selected: bool,
}

/// Accent swatch with concentric double-ring active indicator and `BOLD` selected label (`C09`).
pub fn glass_swatch(
    spec: SwatchSpec<'_>,
    theme: &Theme,
    cx: &mut Context<RootView>,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> gpui::Stateful<Div> {
    let selector = spec.button_selector;
    let ring_outer_selector = spec.ring_outer_selector;
    let ring_inner_selector = spec.ring_inner_selector;
    let color = spec.color;
    let label = spec.label;
    let selected = spec.selected;
    let sel = selector.to_string();
    let outer_id = SharedString::from(format!("{ring_outer_selector}-el"));
    let inner_id = SharedString::from(format!("{ring_inner_selector}-el"));
    let outer_sel = ring_outer_selector.to_string();
    let inner_sel = ring_inner_selector.to_string();
    let label_owned = label.to_string();

    div()
        .id(SharedString::from(sel.clone()))
        .debug_selector(move || sel.clone())
        .role(Role::Button)
        .aria_label(label_owned)
        .cursor_pointer()
        .w(px(58.0))
        .py_1()
        .rounded(px(theme.radius_interactive))
        .flex()
        .flex_col()
        .items_center()
        .gap(px(4.0))
        .child(
            div()
                .id(outer_id)
                .debug_selector(move || outer_sel.clone())
                .size(px(34.0))
                .flex_none()
                .rounded(px(999.0))
                .flex()
                .items_center()
                .justify_center()
                .border_2()
                .border_color(if selected {
                    theme.colors.accent
                } else {
                    theme.colors.hairline_rim
                })
                .child(
                    div()
                        .id(inner_id)
                        .debug_selector(move || inner_sel.clone())
                        .size(px(24.0))
                        .flex_none()
                        .rounded(px(999.0))
                        .border_1()
                        .border_color(if selected {
                            theme.colors.specular_rim
                        } else {
                            theme.colors.border
                        })
                        .bg(color),
                ),
        )
        .child(
            div()
                .text_xs()
                .font_weight(if selected {
                    FontWeight::BOLD
                } else {
                    FontWeight::NORMAL
                })
                .text_color(theme.colors.text_primary)
                .child(label.to_string()),
        )
        .active(|s| s.opacity(0.92))
        .on_click(cx.listener(move |this, _event, _window, cx| {
            action(this, cx);
        }))
}
