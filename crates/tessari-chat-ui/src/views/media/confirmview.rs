//! Manifest-only delete confirmation overlay for Media Studio gallery.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::menus::action_button;
use super::messages::MediaMsg;
use super::text;
use crate::theme::Theme;
use crate::views::RootView;

pub(crate) fn delete_confirm_dialog(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    let ids = &this.media.model.delete_confirm_ids;
    if ids.is_empty() {
        return None;
    }
    let count = ids.len();
    let card = v_flex()
        .id("media-delete-confirm-dialog")
        .debug_selector(|| "media-delete-confirm-dialog".to_string())
        .role(Role::Dialog)
        .aria_label("Confirm gallery delete")
        .w(px(420.0))
        .p(px(16.0))
        .gap(px(12.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(theme.colors.border)
        .bg(theme.colors.surface_overlay)
        .on_mouse_down(gpui::MouseButton::Left, |_e, _w, cx| {
            cx.stop_propagation();
        })
        .child(
            div()
                .text_base()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.colors.text_primary)
                .child("Confirm gallery delete"),
        )
        .child(
            div()
                .id("media-delete-confirm-text")
                .debug_selector(|| "media-delete-confirm-text".to_string())
                .text_sm()
                .text_color(theme.colors.text_primary)
                .child(format!(
                    "Delete {count} selected item(s) from our gallery manifest? Foreign files are never deleted."
                )),
        )
        .child(
            h_flex()
                .w_full()
                .justify_end()
                .gap(px(8.0))
                .child(action_button(
                    "media-delete-cancel",
                    text::CANCEL,
                    false,
                    false,
                    theme,
                    |this, window, cx| {
                        this.dispatch_media(MediaMsg::DeleteCancelled, window, cx);
                    },
                    cx,
                ))
                .child(action_button(
                    "media-delete-confirm",
                    "Confirm delete",
                    true,
                    false,
                    theme,
                    |this, window, cx| {
                        this.dispatch_media(MediaMsg::DeleteConfirmed, window, cx);
                    },
                    cx,
                )),
        );

    Some(
        div()
            .absolute()
            .left(px(0.0))
            .top(px(0.0))
            .w_full()
            .h_full()
            .flex()
            .items_center()
            .justify_center()
            .bg(theme.colors.surface_base.opacity(0.55))
            .child(card)
            .into_any_element(),
    )
}
