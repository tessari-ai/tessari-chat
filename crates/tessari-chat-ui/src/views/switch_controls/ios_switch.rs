//! iOS-style pill switch (44x26 px track, sliding 20x20 px knob) and non-interactive track.

use gpui::{
    div, px, Div, ElementId, InteractiveElement, ParentElement, Role, SharedString, Stateful,
    StatefulInteractiveElement, Styled, Toggled,
};
use gpui_component::h_flex;

use super::model::{IOS_KNOB, IOS_SWITCH_H, IOS_SWITCH_W};
use crate::theme::Theme;

/// Clickable iOS switch; caller attaches `.on_click(...)` when interactive.
pub(crate) fn ios_switch(
    id: impl Into<ElementId>,
    selector: String,
    aria: impl Into<SharedString>,
    on: bool,
    enabled: bool,
    theme: &Theme,
) -> Stateful<Div> {
    let t = theme.colors;
    let knob_selector = format!("{selector}-knob");
    let track = h_flex()
        .id(id)
        .debug_selector(move || selector.clone())
        .role(Role::Switch)
        .aria_label(aria)
        .aria_toggled(if on { Toggled::True } else { Toggled::False })
        .flex_none()
        .w(px(IOS_SWITCH_W))
        .h(px(IOS_SWITCH_H))
        .p(px(2.0))
        .items_center()
        .rounded_full()
        .border_1()
        .border_color(t.border)
        .bg(if on { t.success } else { t.surface_hover });
    let track = if on {
        track.justify_end()
    } else {
        track.justify_start()
    };
    let track = if enabled {
        track.cursor_pointer()
    } else {
        track.cursor_default()
    };
    track.child(knob(theme, knob_selector))
}

/// Non-interactive iOS track visual for embedding inside a clickable outer row
/// (outer row owns the single click handler and selector; no duplicate knob selector).
pub(crate) fn ios_track(on: bool, theme: &Theme) -> Div {
    let t = theme.colors;
    let track = h_flex()
        .flex_none()
        .w(px(IOS_SWITCH_W))
        .h(px(IOS_SWITCH_H))
        .p(px(2.0))
        .items_center()
        .rounded_full()
        .border_1()
        .border_color(t.border)
        .bg(if on { t.success } else { t.surface_hover });
    let track = if on {
        track.justify_end()
    } else {
        track.justify_start()
    };
    track.child(knob_plain(theme))
}

fn knob_plain(theme: &Theme) -> Div {
    let t = theme.colors;
    div()
        .w(px(IOS_KNOB))
        .h(px(IOS_KNOB))
        .rounded_full()
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
}

fn knob(theme: &Theme, knob_selector: String) -> Div {
    knob_plain(theme).debug_selector(move || knob_selector.clone())
}
