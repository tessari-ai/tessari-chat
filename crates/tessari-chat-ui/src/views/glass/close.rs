//! Single canonical modal close button used by every dialog and popover close affordance.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled,
};

use crate::theme::Theme;
use crate::views::RootView;

pub const MODAL_CLOSE_GLYPH: &str = "\u{2715}";

/// Canonical close affordance: 28x28 rounded glass/surface button with visible cross glyph and aria label.
pub fn modal_close_button(
    id: impl Into<SharedString>,
    debug_sel: &str,
    aria: &str,
    theme: &Theme,
    cx: &mut Context<RootView>,
    action: impl Fn(&mut RootView, &mut Context<RootView>) + 'static,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    let id_ss: SharedString = id.into();
    let sel = debug_sel.to_string();
    let aria_owned = aria.to_string();
    div()
        .id(id_ss)
        .debug_selector(move || sel.clone())
        .role(Role::Button)
        .aria_label(aria_owned)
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
        .border_color(if theme.is_glass() {
            t.hairline_rim
        } else {
            t.border
        })
        .text_sm()
        .font_weight(FontWeight::MEDIUM)
        .text_color(t.text_secondary)
        .active(|s| s.opacity(0.82))
        .child(MODAL_CLOSE_GLYPH)
        .on_click(cx.listener(move |this, _event, _window, cx| {
            action(this, cx);
        }))
}
