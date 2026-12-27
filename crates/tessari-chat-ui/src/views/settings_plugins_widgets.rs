//! Small shared controls for the Plugins settings screens (`Theme` tokens, plain text labels).

use gpui::{div, px, InteractiveElement, IntoElement, ParentElement, SharedString, Styled};
use gpui_component::input::{Input, InputState};

use crate::theme::Theme;

/// Dark MCP/Models-style action button using `gpui_component::Button` default dark variant.
pub(crate) fn plugin_button(
    sel: &str,
    label: &str,
    _theme: &Theme,
) -> gpui_component::button::Button {
    gpui_component::button::Button::new(SharedString::from(sel.to_string()))
        .label(label.to_string())
        .accessibility_label(label.to_string())
        .debug_selector({
            let sel_s = sel.to_string();
            move || sel_s
        })
}

/// Dark `gpui_component::Button` confirm button sharing the exact MCP button style and metrics.
pub(crate) fn plugin_primary_button(
    sel: &str,
    label: &str,
    theme: &Theme,
) -> gpui_component::button::Button {
    plugin_button(sel, label, theme)
}

/// Read-only selected folder row shown next to Choose folder controls.
pub(crate) fn plugin_selected_folder_row(
    sel: &str,
    selected: Option<&str>,
    theme: &Theme,
) -> gpui::Stateful<gpui::Div> {
    let text = match selected {
        Some(p) if !p.is_empty() => p.to_string(),
        _ => "No folder selected".to_string(),
    };
    let color = if selected.is_some() {
        theme.colors.text_primary
    } else {
        theme.colors.text_secondary
    };
    div()
        .id(SharedString::from(sel.to_string()))
        .debug_selector({
            let sel_s = sel.to_string();
            move || sel_s
        })
        .w_full()
        .min_w_0()
        .h(px(28.0))
        .items_center()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(theme.colors.border)
        .bg(theme.colors.surface_base)
        .px_2p5()
        .overflow_hidden()
        .child(
            div()
                .text_xs()
                .whitespace_nowrap()
                .text_color(color)
                .child(text),
        )
}

/// Input widget wrapped in a stateful debug-selector container.
pub(crate) fn plugin_input(
    sel: &str,
    input: &gpui::Entity<InputState>,
    theme: &Theme,
) -> impl IntoElement {
    let id_s = sel.to_string();
    let sel_s = sel.to_string();
    div()
        .id(SharedString::from(id_s))
        .debug_selector(move || sel_s)
        .w_full()
        .min_w_0()
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(theme.colors.border)
        .px_2()
        .py_1()
        .child(
            Input::new(input)
                .appearance(false)
                .text_color(theme.colors.text_primary),
        )
}
