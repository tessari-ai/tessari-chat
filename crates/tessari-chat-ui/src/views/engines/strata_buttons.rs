//! Install and Update buttons for our managed standalone Strata engine.

use gpui::{
    div, px, Context, InteractiveElement, IntoElement, ParentElement, SharedString, Styled,
};
use gpui_component::{
    button::{Button, ButtonVariants},
    h_flex, Disableable,
};

use crate::theme::Theme;
use crate::views::RootView;

fn button_wrap(id: &str, child: impl IntoElement) -> gpui::Stateful<gpui::Div> {
    div()
        .id(SharedString::from(id.to_string()))
        .debug_selector(|| id.to_string())
        .child(child)
}

pub(super) fn strata_engine_buttons(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let busy = this.state.engine_busy;
    h_flex()
        .gap(px(theme.space_2))
        .child(button_wrap(
            "strata-engine-install",
            Button::new("strata-engine-install-btn")
                .label("Install")
                .primary()
                .disabled(busy)
                .on_click(cx.listener(|this, _e, _w, cx| {
                    this.install_or_update_strata_engine(false, cx);
                })),
        ))
        .child(button_wrap(
            "strata-engine-update",
            Button::new("strata-engine-update-btn")
                .label("Update")
                .outline()
                .disabled(busy)
                .on_click(cx.listener(|this, _e, _w, cx| {
                    this.install_or_update_strata_engine(true, cx);
                })),
        ))
}
