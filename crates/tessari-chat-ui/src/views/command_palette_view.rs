//! Slash command/skill palette popup widget: pinned first-row search input,
//! bounded scrollable option list below it, and non-color selection feedback.

use gpui::{
    div, px, Context, Entity, FontWeight, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::input::{Input, InputState};
use gpui_component::{h_flex, v_flex};

use super::root::RootView;
use crate::theme::Theme;

/// Renders the open palette card. The search input is always the first row
/// above the scrollable options; option indices match `filtered` positions.
pub(crate) fn render_command_palette(
    search_input: &Entity<InputState>,
    rows: &[(String, String, &'static str)],
    selected_index: usize,
    scroll_handle: &gpui::ScrollHandle,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let highlight = crate::commands::clamp_palette_index(selected_index, rows.len());

    let search_row = div()
        .w_full()
        .px_2()
        .py_1()
        .border_b_1()
        .border_color(t.border)
        .child(
            Input::new(search_input)
                .appearance(false)
                .aria_label("Search commands and skills"),
        );

    let options: Vec<gpui::AnyElement> = if rows.is_empty() {
        vec![div()
            .w_full()
            .px_2()
            .py_1()
            .text_xs()
            .text_color(t.text_secondary)
            .child("No matching commands")
            .into_any_element()]
    } else {
        rows.iter()
            .enumerate()
            .map(|(at, (command, description, icon))| {
                let selected = at == highlight;
                let command_for_click = command.clone();
                h_flex()
                    .id(SharedString::from(format!("palette-{at}")))
                    .debug_selector(move || format!("palette-row-{at}"))
                    .role(gpui::Role::MenuItem)
                    .aria_label(format!("Select command {command}"))
                    .w_full()
                    .h(px(28.0))
                    .flex_none()
                    .items_center()
                    .gap(px(theme.space_2))
                    .px(px(theme.space_2))
                    .overflow_hidden()
                    .rounded(px(theme.radius_interactive))
                    .bg(if selected {
                        t.surface_raised
                    } else {
                        t.surface_base
                    })
                    .cursor_pointer()
                    .child(
                        div()
                            .debug_selector(move || format!("palette-marker-{at}"))
                            .w(px(14.0))
                            .flex_none()
                            .text_xs()
                            .text_color(t.accent)
                            .child(if selected { "\u{25b8}" } else { "" }),
                    )
                    .child(
                        div()
                            .debug_selector(move || format!("palette-icon-{at}"))
                            .w(px(16.0))
                            .flex_none()
                            .whitespace_nowrap()
                            .text_xs()
                            .text_color(t.accent)
                            .child(*icon),
                    )
                    .child(
                        div()
                            .debug_selector(move || format!("palette-cmd-{at}"))
                            .w(px(210.0))
                            .flex_none()
                            .whitespace_nowrap()
                            .overflow_hidden()
                            .text_ellipsis()
                            .text_xs()
                            .font_weight(if selected {
                                FontWeight::SEMIBOLD
                            } else {
                                FontWeight::MEDIUM
                            })
                            .text_color(t.text_primary)
                            .child(command.clone()),
                    )
                    .child(
                        div()
                            .debug_selector(move || format!("palette-desc-{at}"))
                            .flex_1()
                            .min_w_0()
                            .whitespace_nowrap()
                            .overflow_hidden()
                            .text_ellipsis()
                            .text_xs()
                            .text_color(t.text_secondary)
                            .child(description.clone()),
                    )
                    .on_click(cx.listener(move |this, _event, window, cx| {
                        this.insert_palette_command(format!("{command_for_click} "), window, cx);
                    }))
                    .into_any_element()
            })
            .collect()
    };

    let options_list = v_flex()
        .id("command-palette-options")
        .debug_selector(|| "command-palette-options".to_string())
        .w_full()
        .max_h(px(200.0))
        .track_scroll(scroll_handle)
        .on_scroll(
            |_: &gpui::ScrollEvent, _: &mut gpui::Window, cx: &mut gpui::App| {
                cx.stop_propagation();
            },
        )
        .overflow_y_scroll()
        .py(px(2.0))
        .children(options);

    v_flex()
        .id("command-palette")
        .debug_selector(|| "command-palette".to_string())
        .role(gpui::Role::Menu)
        .aria_label("Slash commands")
        .w_full()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_base)
        .child(search_row)
        .child(options_list)
        .child(
            div()
                .px_2()
                .py_1()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Up/Down select | Tab insert | Enter run | Esc close"),
        )
        .on_mouse_down_out(cx.listener(|this, _event, _window, cx| {
            this.close_palette_popup();
            cx.notify();
        }))
        .into_any_element()
}
